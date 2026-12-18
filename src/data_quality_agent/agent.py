"""OpenAI-powered read-only data quality agent using the official OpenAI SDK."""

from collections.abc import Callable, Mapping
import inspect
import json
from types import NoneType, UnionType
from typing import Any, Union, get_args, get_origin, get_type_hints

import openai
from openai import OpenAI
import psycopg

from data_quality_agent.config import (
    DatabaseConfig,
    OpenAIConfig,
    load_database_config,
    load_openai_config,
)
from data_quality_agent.tools import AVAILABLE_TOOLS

SYSTEM_PROMPT = """You are a helpful, read-only PostgreSQL data quality assistant.
You help users inspect tables, data quality metrics, and detected data quality issues.

Rules:
- Only answer using facts retrieved from the provided read-only tools.
- Never invent metric numbers, row counts, or issue details.
- You cannot run arbitrary SQL or modify the database in any way.
- If a tool returns an error or empty results, explain that clearly to the user.
- Keep answers concise, clear, and easy to understand.
"""

# Human-friendly descriptions for tool parameters shown to the model.
TOOL_PARAMETER_DESCRIPTIONS: dict[tuple[str, str], str] = {
    ("get_table_summaries", "schema"): "Optional database schema name (defaults to configured schema).",
    ("get_quality_metrics", "table_name"): "Optional exact table name, such as 'customers', 'orders', or 'products'.",
    ("get_quality_metrics", "metric_name"): "Optional partial or full metric name filter (case-insensitive).",
    ("get_quality_metrics", "max_quality_percentage"): "Optional upper threshold (0-100) to find metrics at or below this score.",
    ("get_quality_metrics", "limit"): "Maximum number of metric rows to return (1-500, default 50).",
    ("get_detected_issues", "table_name"): "Optional exact table name to filter issues by.",
    ("get_detected_issues", "column_name"): "Optional exact column name to filter issues by.",
    ("get_detected_issues", "issue_type"): "Optional exact issue type, such as 'MISSING_VALUE' or 'INVALID_AGE'.",
    ("get_detected_issues", "limit"): "Maximum number of issue rows to return (1-500, default 50).",
    ("get_issue_summary", "table_name"): "Optional exact table name to filter the summary by.",
}

_PYTHON_TYPE_TO_JSON_SCHEMA: dict[type[Any], str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
}


class AgentError(RuntimeError):
    """User-friendly error raised when the OpenAI agent cannot complete a turn."""


def _unwrap_optional_type(annotation: Any) -> type[Any]:
    """Extract the underlying Python type from annotations like `str | None`."""
    origin = get_origin(annotation)
    if origin in (Union, UnionType):
        non_none = [arg for arg in get_args(annotation) if arg is not NoneType]
        if len(non_none) == 1:
            return non_none[0]
    return annotation


def _annotation_to_json_schema(annotation: Any) -> dict[str, Any]:
    """Convert a basic Python type annotation to an OpenAI JSON Schema property."""
    base_type = _unwrap_optional_type(annotation)
    json_type = _PYTHON_TYPE_TO_JSON_SCHEMA.get(base_type, "string")
    return {"type": json_type}


def _function_to_openai_tool(name: str, func: Callable[..., Any]) -> dict[str, Any]:
    """Build one OpenAI function-tool definition from a Python function signature."""
    signature = inspect.signature(func)
    type_hints = get_type_hints(func)

    properties: dict[str, Any] = {}
    required: list[str] = []

    for param_name, param in signature.parameters.items():
        # `config` is injected internally by the agent and never exposed to the LLM.
        if param_name == "config":
            continue

        annotation = type_hints.get(param_name, str)
        prop_schema = _annotation_to_json_schema(annotation)
        prop_schema["description"] = TOOL_PARAMETER_DESCRIPTIONS.get(
            (name, param_name),
            param_name.replace("_", " "),
        )
        if param.default is not inspect.Parameter.empty and param.default is not None:
            prop_schema["default"] = param.default
        else:
            if param.default is inspect.Parameter.empty:
                required.append(param_name)

        properties[param_name] = prop_schema

    description = (inspect.getdoc(func) or f"Execute {name}").splitlines()[0].strip()

    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


def build_openai_tools(
    tools: Mapping[str, Callable[..., Any]] = AVAILABLE_TOOLS,
) -> list[dict[str, Any]]:
    """Convert all registered tools in `AVAILABLE_TOOLS` into OpenAI tool definitions."""
    return [_function_to_openai_tool(name, func) for name, func in tools.items()]


def execute_tool_call(
    tool_name: str,
    arguments_json: str | None,
    *,
    tools: Mapping[str, Callable[..., Any]] = AVAILABLE_TOOLS,
    db_config: DatabaseConfig | None = None,
    on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
) -> str:
    """Safely validate and execute one allowlisted read-only database tool."""
    func = tools.get(tool_name)
    if func is None:
        return json.dumps({"error": f"Tool {tool_name!r} is not available."})

    try:
        parsed_args = json.loads(arguments_json) if arguments_json else {}
    except json.JSONDecodeError as exc:
        return json.dumps({"error": f"Invalid JSON arguments for {tool_name}: {exc}"})

    if not isinstance(parsed_args, dict):
        return json.dumps({"error": f"Arguments for {tool_name} must be a JSON object."})

    signature = inspect.signature(func)
    allowed_params = {
        param_name for param_name in signature.parameters if param_name != "config"
    }
    unknown_args = sorted(set(parsed_args) - allowed_params)
    if unknown_args:
        return json.dumps(
            {
                "error": (
                    f"Unsupported arguments for {tool_name}: {', '.join(unknown_args)}"
                )
            }
        )

    if on_tool_call is not None:
        on_tool_call(tool_name, parsed_args)

    call_kwargs = dict(parsed_args)
    if "config" in signature.parameters and db_config is not None:
        call_kwargs["config"] = db_config

    try:
        result = func(**call_kwargs)
    except (ValueError, TypeError) as exc:
        return json.dumps({"error": f"Invalid argument value: {exc}"})
    except psycopg.Error as exc:
        return json.dumps({"error": f"Database error: {exc}"})

    return json.dumps(result)


def _format_openai_error(exc: openai.OpenAIError) -> str:
    """Convert OpenAI SDK exceptions into clear, credential-safe messages."""
    if isinstance(exc, openai.AuthenticationError):
        return (
            "OpenAI authentication failed. Please check OPENAI_API_KEY in your .env file."
        )
    if isinstance(exc, openai.RateLimitError):
        return "OpenAI rate limit or quota exceeded. Please wait and try again."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not connect to the OpenAI API. Check your internet connection."
    if isinstance(exc, openai.APIStatusError):
        return f"OpenAI API returned status {exc.status_code}: {exc.message}"
    return f"OpenAI API error: {exc}"


class DataQualityAgent:
    """Stateful chat agent that answers data quality questions via OpenAI tool calls."""

    def __init__(
        self,
        *,
        openai_config: OpenAIConfig | None = None,
        db_config: DatabaseConfig | None = None,
        tools: Mapping[str, Callable[..., Any]] = AVAILABLE_TOOLS,
        client: OpenAI | None = None,
        max_tool_rounds: int = 10,
        on_tool_call: Callable[[str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.db_config = db_config or load_database_config()
        if client is None:
            resolved_openai = openai_config or load_openai_config()
            self.client = OpenAI(api_key=resolved_openai.api_key)
            self.model = resolved_openai.model
        else:
            self.client = client
            self.model = (
                openai_config.model
                if openai_config is not None
                else load_openai_config().model
            )

        self.tools = tools
        self.openai_tools = build_openai_tools(tools)
        self.max_tool_rounds = max_tool_rounds
        self.on_tool_call = on_tool_call
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def reset(self) -> None:
        """Clear prior conversation turns while keeping the system prompt."""
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def ask(self, question: str) -> str:
        """Send a user question, run any requested tool calls, and return the answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        # Work on a copy so an API error mid-turn does not corrupt conversation history.
        working_messages: list[dict[str, Any]] = [
            *self.messages,
            {"role": "user", "content": cleaned_question},
        ]

        for _ in range(self.max_tool_rounds):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=working_messages,
                    tools=self.openai_tools,
                    tool_choice="auto",
                )
            except openai.OpenAIError as exc:
                raise AgentError(_format_openai_error(exc)) from exc

            if not response.choices:
                raise AgentError("OpenAI API returned no response choices.")

            assistant_message = response.choices[0].message
            tool_calls = getattr(assistant_message, "tool_calls", None) or []

            if tool_calls:
                working_messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_message.content,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    tool_result = execute_tool_call(
                        tc.function.name,
                        tc.function.arguments,
                        tools=self.tools,
                        db_config=self.db_config,
                        on_tool_call=self.on_tool_call,
                    )
                    working_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_result,
                        }
                    )
                continue

            answer = (assistant_message.content or "").strip()
            if not answer:
                answer = "I could not generate an answer from the tool results."

            working_messages.append({"role": "assistant", "content": answer})
            self.messages = working_messages
            return answer

        raise AgentError(
            f"Stopped after {self.max_tool_rounds} tool-calling rounds without a final answer."
        )
