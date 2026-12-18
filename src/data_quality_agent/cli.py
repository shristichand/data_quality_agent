"""Simple CLI entrypoint to verify read-only PostgreSQL data quality tools."""

import json

from data_quality_agent.config import get_openai_api_key, load_database_config
from data_quality_agent.tools import (
    get_detected_issues,
    get_issue_summary,
    get_quality_metrics,
    get_table_summaries,
)


def main() -> None:
    """Run a quick read-only check against PostgreSQL and print sample outputs."""
    config = load_database_config()
    api_key = get_openai_api_key()

    print(
        f"Connected configuration: host={config.host}, port={config.port}, "
        f"database={config.dbname}, schema={config.schema}"
    )
    print(f"OpenAI API key configured: {'yes' if api_key else 'no (next step)'}\n")

    print("=== Table Summaries ===")
    print(json.dumps(get_table_summaries(config=config), indent=2))

    print("\n=== Quality Metrics (lowest quality first) ===")
    print(json.dumps(get_quality_metrics(limit=10, config=config), indent=2))

    print("\n=== Issue Summary ===")
    print(json.dumps(get_issue_summary(config=config), indent=2))

    print("\n=== Recent Detected Issues (top 5) ===")
    print(json.dumps(get_detected_issues(limit=5, config=config), indent=2))


if __name__ == "__main__":
    main()
