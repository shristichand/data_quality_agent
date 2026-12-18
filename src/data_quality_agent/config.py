"""Configuration loader for database and OpenAI environment variables."""

from dataclasses import dataclass, field
import os
from dotenv import load_dotenv


@dataclass(frozen=True)
class DatabaseConfig:
    """PostgreSQL connection settings loaded from environment variables."""

    host: str
    port: int
    dbname: str
    user: str
    password: str = field(repr=False)
    schema: str = "dq"

    def to_connect_kwargs(self) -> dict[str, object]:
        """Return keyword arguments for psycopg.connect() with read-only defaults."""
        kwargs: dict[str, object] = {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            # Enforce read-only mode and a 5-second query timeout in PostgreSQL itself.
            "options": "-c default_transaction_read_only=on -c statement_timeout=5000",
        }
        if self.password:
            kwargs["password"] = self.password
        return kwargs


@dataclass(frozen=True)
class OpenAIConfig:
    """OpenAI API settings loaded from environment variables."""

    api_key: str = field(repr=False)
    model: str


def load_database_config(load_env: bool = True) -> DatabaseConfig:
    """Load PostgreSQL settings from .env and process environment variables."""
    if load_env:
        load_dotenv()

    host = os.getenv("PGHOST", "localhost").strip()
    port_raw = os.getenv("PGPORT", "5432").strip()
    dbname = os.getenv("PGDATABASE", "").strip()
    user = os.getenv("PGUSER", "").strip()
    password = os.getenv("PGPASSWORD", "")
    schema = os.getenv("DB_SCHEMA", "dq").strip() or "dq"

    if not dbname:
        raise ValueError("Missing required environment variable: PGDATABASE")
    if not user:
        raise ValueError("Missing required environment variable: PGUSER")

    try:
        port = int(port_raw)
    except ValueError as exc:
        raise ValueError(f"PGPORT must be an integer, got {port_raw!r}") from exc

    if not 1 <= port <= 65535:
        raise ValueError(f"PGPORT must be between 1 and 65535, got {port}")

    return DatabaseConfig(
        host=host,
        port=port,
        dbname=dbname,
        user=user,
        password=password,
        schema=schema,
    )


def load_openai_config(load_env: bool = True) -> OpenAIConfig:
    """Load OpenAI API key and model name from .env and environment variables."""
    if load_env:
        load_dotenv()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "").strip()

    if not api_key:
        raise ValueError("Missing required environment variable: OPENAI_API_KEY")
    if not model:
        raise ValueError(
            "Missing required environment variable: OPENAI_MODEL (for example, gpt-4o-mini)"
        )

    return OpenAIConfig(api_key=api_key, model=model)


def get_openai_api_key(load_env: bool = True) -> str | None:
    """Return OPENAI_API_KEY if configured, otherwise None."""
    if load_env:
        load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    return api_key or None
