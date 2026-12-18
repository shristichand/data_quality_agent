# Data Quality Agent

A beginner-friendly Python 3.12 AI agent project managed with `uv` that connects securely (read-only) to the `data_quality_profiler` PostgreSQL database and uses the official OpenAI Python SDK directly (no LangChain or other agent frameworks).

## Project Structure

- `.python-version` — Pins Python 3.12 for `uv`.
- `pyproject.toml` — Project metadata and dependencies (`openai`, `psycopg[binary]`, `python-dotenv`, plus `pytest` for tests).
- `.env.example` — Safe template showing required environment variables.
- `.env` — Local configuration (ignored by git via `.gitignore`).
- `src/data_quality_agent/config.py` — Loads and validates PostgreSQL (`PG*`, `DB_SCHEMA`) and OpenAI (`OPENAI_API_KEY`, `OPENAI_MODEL`) settings from `.env`.
- `src/data_quality_agent/db.py` — Opens read-only PostgreSQL connections (`default_transaction_read_only=on`, `statement_timeout=5000`) and serializes rows to JSON-friendly types.
- `src/data_quality_agent/tools.py` — Read-only database tools (`get_table_summaries`, `get_quality_metrics`, `get_detected_issues`, `get_issue_summary`) registered in `AVAILABLE_TOOLS`.
- `src/data_quality_agent/agent.py` — Converts `AVAILABLE_TOOLS` into OpenAI tool schemas and runs the OpenAI tool-calling agent loop.
- `src/data_quality_agent/cli.py` — Terminal chat interface (plus `--check` and `--ask` modes).
- `tests/` — Unit and integration tests covering config, read-only enforcement, database tools, and the agent loop.

## How the Agent Loop Works

1. **Tool Registration (`build_openai_tools`)**: Each Python function in `AVAILABLE_TOOLS` is converted into an OpenAI JSON Schema tool definition (with `additionalProperties: false` and internal `config` hidden).
2. **Send User Question**: `DataQualityAgent.ask()` appends the user's question to the conversation history and calls `client.chat.completions.create(...)` with the model from `OPENAI_MODEL` and the tool definitions.
3. **Handle Tool Calls**: If the model responds with one or more `tool_calls`, `execute_tool_call()` verifies the tool name is in `AVAILABLE_TOOLS`, validates its arguments, runs the read-only Python function, and appends each JSON result as a `tool` role message.
4. **Repeat or Finish**: The updated messages are sent back to the model so it can either request additional tool calls (multi-step reasoning) or produce the final plain-English answer. Arbitrary SQL and database writes are never allowed.

## Usage

1. Add your `OPENAI_API_KEY` (and adjust `OPENAI_MODEL` if desired, default `gpt-4o-mini`) in `.env`.
2. Start the interactive terminal chat:

```bash
uv run data-quality-agent
```

Other helpful commands:

```bash
# Ask a single question and exit
uv run data-quality-agent --ask "Which table has the lowest data quality?"

# Run the read-only database check without calling OpenAI
uv run data-quality-agent --check

# Run the test suite
uv run pytest -v
```
