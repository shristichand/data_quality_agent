# Data Quality Agent

A beginner-friendly Python 3.12 project managed with `uv` that connects securely (read-only) to the `data_quality_profiler` PostgreSQL database. It provides plain Python database tools without heavy agent frameworks, ready for direct OpenAI API tool calling in the next step.

## Project Structure

- `.python-version` — Pins Python 3.12 for `uv`.
- `pyproject.toml` — Project metadata and dependencies (`psycopg[binary]`, `python-dotenv`, `openai`, plus `pytest` for tests).
- `.env.example` — Safe template showing required environment variables.
- `.env` — Local configuration (ignored by git via `.gitignore`).
- `src/data_quality_agent/config.py` — Loads and validates PostgreSQL and OpenAI settings from environment variables.
- `src/data_quality_agent/db.py` — Creates read-only PostgreSQL connections (`default_transaction_read_only=on`) and converts rows to JSON-friendly dictionaries.
- `src/data_quality_agent/tools.py` — Read-only database tools (`get_table_summaries`, `get_quality_metrics`, `get_detected_issues`, `get_issue_summary`).
- `src/data_quality_agent/cli.py` — Simple script to test the database connection and print sample outputs.
- `tests/test_tools.py` — Tests covering config validation, read-only enforcement, and all database tools.

## Usage

Run the verification demo:

```bash
uv run data-quality-agent
```

Run the test suite:

```bash
uv run pytest
```
