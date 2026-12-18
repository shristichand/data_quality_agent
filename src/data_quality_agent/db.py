"""Read-only PostgreSQL connection and query execution helpers."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

import psycopg
from psycopg.abc import Params, Query
from psycopg.rows import dict_row

from data_quality_agent.config import DatabaseConfig, load_database_config


def get_readonly_connection(
    config: DatabaseConfig | None = None,
) -> psycopg.Connection[dict[str, Any]]:
    """Open a read-only PostgreSQL connection returning rows as dictionaries."""
    db_config = config or load_database_config()
    return psycopg.connect(
        **db_config.to_connect_kwargs(),
        row_factory=dict_row,
    )


def _serialize_value(value: Any) -> Any:
    """Convert PostgreSQL types (Decimal, date, datetime) into JSON-friendly values."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
    """Convert all column values in a row dict into JSON-friendly values."""
    return {key: _serialize_value(value) for key, value in row.items()}


def fetch_all(
    query: Query,
    params: Params | None = None,
    config: DatabaseConfig | None = None,
) -> list[dict[str, Any]]:
    """Execute a read-only SELECT query and return serialized row dictionaries."""
    with get_readonly_connection(config=config) as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
    return [_serialize_row(row) for row in rows]
