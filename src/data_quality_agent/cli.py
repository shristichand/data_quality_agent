"""Terminal chat interface and read-only DB check CLI for the Data Quality Agent."""

import argparse
import json
import sys
from typing import Any

from data_quality_agent.agent import AgentError, DataQualityAgent
from data_quality_agent.config import (
    get_openai_api_key,
    load_database_config,
    load_openai_config,
)
from data_quality_agent.tools import (
    get_detected_issues,
    get_issue_summary,
    get_quality_metrics,
    get_table_summaries,
)


def run_db_check() -> int:
    """Run a quick read-only check against PostgreSQL and print sample outputs."""
    try:
        config = load_database_config()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    api_key = get_openai_api_key()
    print(
        f"Connected configuration: host={config.host}, port={config.port}, "
        f"database={config.dbname}, schema={config.schema}"
    )
    print(f"OpenAI API key configured: {'yes' if api_key else 'no'}\n")

    print("=== Table Summaries ===")
    print(json.dumps(get_table_summaries(config=config), indent=2))

    print("\n=== Quality Metrics (lowest quality first) ===")
    print(json.dumps(get_quality_metrics(limit=10, config=config), indent=2))

    print("\n=== Issue Summary ===")
    print(json.dumps(get_issue_summary(config=config), indent=2))

    print("\n=== Recent Detected Issues (top 5) ===")
    print(json.dumps(get_detected_issues(limit=5, config=config), indent=2))
    return 0


def _print_tool_call(tool_name: str, arguments: dict[str, Any]) -> None:
    """Display each read-only tool invocation so users can see what the agent queried."""
    formatted_args = ", ".join(f"{k}={v!r}" for k, v in arguments.items())
    print(f"  [tool] {tool_name}({formatted_args})")


def run_chat(single_question: str | None = None) -> int:
    """Start the interactive terminal chat loop (or answer one question via --ask)."""
    try:
        db_config = load_database_config()
        openai_config = load_openai_config()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        print("Tip: copy .env.example to .env and set your credentials.", file=sys.stderr)
        return 1

    agent = DataQualityAgent(
        openai_config=openai_config,
        db_config=db_config,
        on_tool_call=_print_tool_call,
    )

    if single_question is not None:
        try:
            answer = agent.ask(single_question)
        except (AgentError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(answer)
        return 0

    print("Data Quality AI Agent (Read-Only PostgreSQL)")
    print(f"Database: {db_config.dbname} (schema: {db_config.schema}) | Model: {openai_config.model}")
    print("Type a question about your data quality, 'clear' to reset, or 'exit' to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            return 0

        if not user_input:
            continue

        command = user_input.lower()
        if command in {"exit", "quit", "q"}:
            print("Goodbye!")
            return 0
        if command == "clear":
            agent.reset()
            print("Conversation history cleared.\n")
            continue

        try:
            answer = agent.ask(user_input)
            print(f"\nAgent: {answer}\n")
        except AgentError as exc:
            print(f"\n[error] {exc}\n", file=sys.stderr)
        except Exception as exc:  # pragma: no cover - defensive fallback for interactive loop
            print(f"\n[error] Unexpected failure: {exc}\n", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="data-quality-agent",
        description="Read-only OpenAI data quality assistant for PostgreSQL.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run a read-only PostgreSQL connection & tools check without calling OpenAI.",
    )
    parser.add_argument(
        "--ask",
        metavar="QUESTION",
        help="Ask a single question and exit instead of starting interactive chat.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check:
        return run_db_check()
    return run_chat(single_question=args.ask)


if __name__ == "__main__":
    raise SystemExit(main())
