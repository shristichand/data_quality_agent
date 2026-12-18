"""Tests for OpenAI tool conversion, agent loop, safety checks, and error handling."""

import json
from types import SimpleNamespace

import httpx2
import openai
import pytest

from data_quality_agent.agent import (
    AgentError,
    DataQualityAgent,
    build_openai_tools,
    execute_tool_call,
)
from data_quality_agent.cli import main
from data_quality_agent.config import DatabaseConfig, OpenAIConfig, load_openai_config
from data_quality_agent.tools import AVAILABLE_TOOLS


def _make_completion(content: str | None = None, tool_calls: list[SimpleNamespace] | None = None):
    """Build a minimal object matching OpenAI's ChatCompletion response shape."""
    message = SimpleNamespace(content=content, tool_calls=tool_calls or [])
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def _make_tool_call(call_id: str, name: str, arguments: dict | str) -> SimpleNamespace:
    """Build a minimal object matching OpenAI's tool_call object."""
    args_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=args_str),
    )


class _FakeCompletions:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


class _FakeOpenAIClient:
    def __init__(self, responses: list[object]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def test_load_openai_config_requires_key_and_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing OPENAI_API_KEY or OPENAI_MODEL should fail clearly; repr masks key."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        load_openai_config(load_env=False)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-value")
    with pytest.raises(ValueError, match="OPENAI_MODEL"):
        load_openai_config(load_env=False)

    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")
    cfg = load_openai_config(load_env=False)
    assert cfg.model == "gpt-4o-mini"
    assert "sk-secret-value" not in repr(cfg)


def test_build_openai_tools_covers_all_available_tools() -> None:
    """Every tool in AVAILABLE_TOOLS converts to a strict OpenAI function schema."""
    schemas = build_openai_tools()
    names = [item["function"]["name"] for item in schemas]

    assert names == list(AVAILABLE_TOOLS.keys())
    for item in schemas:
        assert item["type"] == "function"
        fn = item["function"]
        assert fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        assert params["additionalProperties"] is False
        assert "config" not in params["properties"]


def test_execute_tool_call_blocks_unknown_tools_and_bad_args() -> None:
    """Arbitrary SQL/unknown tools and unsupported kwargs must be rejected."""
    unknown = json.loads(execute_tool_call("run_sql", '{"query": "DELETE FROM dq.customers"}'))
    assert "error" in unknown

    bad_json = json.loads(execute_tool_call("get_quality_metrics", "{not json"))
    assert "error" in bad_json

    bad_type = json.loads(execute_tool_call("get_quality_metrics", "[]"))
    assert "error" in bad_type

    extra_arg = json.loads(
        execute_tool_call("get_quality_metrics", '{"sql": "DROP TABLE dq.customers"}')
    )
    assert "Unsupported arguments" in extra_arg["error"]

    out_of_range = json.loads(execute_tool_call("get_quality_metrics", '{"limit": 9999}'))
    assert "error" in out_of_range


def test_execute_tool_call_handles_db_errors_gracefully() -> None:
    """Database connection failures return JSON errors rather than crashing."""
    bad_db = DatabaseConfig(
        host="127.0.0.1",
        port=59999,
        dbname="nonexistent",
        user="nobody",
        password="",
    )
    result = json.loads(execute_tool_call("get_table_summaries", "{}", db_config=bad_db))
    assert result["error"].startswith("Database error:")


def test_agent_loop_supports_multiple_and_sequential_tool_calls() -> None:
    """Agent executes parallel and multi-round DB tool calls and returns final answer."""
    fake_client = _FakeOpenAIClient(
        responses=[
            # Round 1: model requests two tool calls in parallel
            _make_completion(
                tool_calls=[
                    _make_tool_call("call_1", "get_table_summaries", {}),
                    _make_tool_call("call_2", "get_issue_summary", {}),
                ]
            ),
            # Round 2: model requests one more follow-up tool call
            _make_completion(
                tool_calls=[
                    _make_tool_call(
                        "call_3",
                        "get_quality_metrics",
                        {"table_name": "products", "limit": 5},
                    )
                ]
            ),
            # Round 3: final answer
            _make_completion(content="Products has an average quality score of 75%."),
        ]
    )

    observed_calls: list[tuple[str, dict]] = []
    agent = DataQualityAgent(
        openai_config=OpenAIConfig(api_key="test-key", model="gpt-4o-mini"),
        client=fake_client,  # type: ignore[arg-type]
        on_tool_call=lambda name, args: observed_calls.append((name, args)),
    )

    answer = agent.ask("Which table has the lowest quality score?")
    assert answer == "Products has an average quality score of 75%."
    assert [name for name, _ in observed_calls] == [
        "get_table_summaries",
        "get_issue_summary",
        "get_quality_metrics",
    ]
    assert len(fake_client.completions.calls) == 3

    # Verify tool results sent back to the model contain real PostgreSQL data
    tool_messages = [m for m in agent.messages if m["role"] == "tool"]
    assert len(tool_messages) == 3
    products_metrics = json.loads(tool_messages[2]["content"])
    assert any(row["table_name"] == "products" for row in products_metrics)


def test_agent_handles_openai_api_errors_gracefully() -> None:
    """OpenAI SDK errors become clean AgentError messages without corrupting history."""
    request = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")
    response = httpx2.Response(401, request=request)
    auth_error = openai.AuthenticationError(
        "Invalid API key sk-should-not-leak",
        response=response,
        body=None,
    )

    fake_client = _FakeOpenAIClient(responses=[auth_error])
    agent = DataQualityAgent(
        openai_config=OpenAIConfig(api_key="sk-should-not-leak", model="gpt-4o-mini"),
        client=fake_client,  # type: ignore[arg-type]
    )

    with pytest.raises(AgentError, match="OPENAI_API_KEY"):
        agent.ask("Show me quality metrics")

    # History still contains only the system prompt after a failed turn.
    assert len(agent.messages) == 1
    assert agent.messages[0]["role"] == "system"


def test_cli_check_and_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """--check succeeds against DB; --ask fails cleanly if OPENAI_API_KEY is missing."""
    assert main(["--check"]) == 0

    monkeypatch.setenv("OPENAI_API_KEY", "")
    assert main(["--ask", "What issues exist?"]) == 1
