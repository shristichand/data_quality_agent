"""Read-only database tools for inspecting data quality metrics, issues, and tables."""

from collections.abc import Callable
from typing import Any

from psycopg import sql

from data_quality_agent.config import DatabaseConfig, load_database_config
from data_quality_agent.db import fetch_all


def _validate_limit(limit: int) -> int:
    """Ensure result limits stay within safe, predictable bounds."""
    if not 1 <= limit <= 500:
        raise ValueError(f"limit must be between 1 and 500, got {limit}")
    return limit


def _build_where_clause(
    filters: list[tuple[sql.Composable, Any]],
) -> tuple[sql.Composable, list[Any]]:
    """Combine optional SQL filter conditions into a parameterized WHERE clause."""
    if not filters:
        return sql.SQL(""), []

    clauses = [condition for condition, _ in filters]
    params = [value for _, value in filters]
    where_sql = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(clauses)
    return where_sql, params


def get_table_summaries(
    schema: str | None = None,
    config: DatabaseConfig | None = None,
) -> list[dict[str, Any]]:
    """Retrieve schema metadata, estimated row counts, and quality rollups per table."""
    db_config = config or load_database_config()
    target_schema = schema or db_config.schema

    metrics_table = sql.Identifier(target_schema, "quality_metrics")
    issues_table = sql.Identifier(target_schema, "quality_issues")

    tables_query = sql.SQL(
        """
        SELECT
            t.table_schema,
            t.table_name,
            COALESCE(s.n_live_tup, 0) AS estimated_rows,
            COALESCE(m.metric_count, 0) AS metric_count,
            m.avg_quality_percentage,
            m.profiled_records,
            COALESCE(i.issue_count, 0) AS issue_count
        FROM information_schema.tables AS t
        LEFT JOIN pg_stat_user_tables AS s
            ON s.schemaname = t.table_schema
            AND s.relname = t.table_name
        LEFT JOIN (
            SELECT
                table_name,
                COUNT(*) AS metric_count,
                ROUND(AVG(quality_percentage), 2) AS avg_quality_percentage,
                MAX(total_records) AS profiled_records
            FROM {metrics_table}
            GROUP BY table_name
        ) AS m
            ON m.table_name = t.table_name
        LEFT JOIN (
            SELECT
                table_name,
                COUNT(*) AS issue_count
            FROM {issues_table}
            GROUP BY table_name
        ) AS i
            ON i.table_name = t.table_name
        WHERE t.table_schema = %s
          AND t.table_type = 'BASE TABLE'
        ORDER BY t.table_name ASC
        """
    ).format(metrics_table=metrics_table, issues_table=issues_table)

    columns_query = sql.SQL(
        """
        SELECT
            table_name,
            column_name,
            data_type,
            is_nullable
        FROM information_schema.columns
        WHERE table_schema = %s
        ORDER BY table_name ASC, ordinal_position ASC
        """
    )

    tables = fetch_all(tables_query, (target_schema,), config=db_config)
    columns = fetch_all(columns_query, (target_schema,), config=db_config)

    columns_by_table: dict[str, list[dict[str, Any]]] = {}
    for col in columns:
        table_name = col["table_name"]
        columns_by_table.setdefault(table_name, []).append(
            {
                "column_name": col["column_name"],
                "data_type": col["data_type"],
                "is_nullable": col["is_nullable"] == "YES",
            }
        )

    for table in tables:
        table_cols = columns_by_table.get(table["table_name"], [])
        table["column_count"] = len(table_cols)
        table["columns"] = table_cols

    return tables


def get_quality_metrics(
    table_name: str | None = None,
    metric_name: str | None = None,
    max_quality_percentage: float | None = None,
    limit: int = 50,
    config: DatabaseConfig | None = None,
) -> list[dict[str, Any]]:
    """Retrieve quality metric records, optionally filtered by table or score threshold."""
    _validate_limit(limit)
    db_config = config or load_database_config()
    metrics_table = sql.Identifier(db_config.schema, "quality_metrics")

    filters: list[tuple[sql.Composable, Any]] = []
    if table_name:
        filters.append((sql.SQL("table_name = %s"), table_name))
    if metric_name:
        filters.append((sql.SQL("metric_name ILIKE %s"), f"%{metric_name}%"))
    if max_quality_percentage is not None:
        filters.append((sql.SQL("quality_percentage <= %s"), max_quality_percentage))

    where_sql, params = _build_where_clause(filters)
    params.append(limit)

    query = sql.SQL(
        """
        SELECT
            metric_id,
            table_name,
            metric_name,
            total_records,
            affected_records,
            quality_percentage,
            calculated_at
        FROM {metrics_table}
        {where_sql}
        ORDER BY quality_percentage ASC, metric_id ASC
        LIMIT %s
        """
    ).format(metrics_table=metrics_table, where_sql=where_sql)

    return fetch_all(query, tuple(params), config=db_config)


def get_detected_issues(
    table_name: str | None = None,
    column_name: str | None = None,
    issue_type: str | None = None,
    limit: int = 50,
    config: DatabaseConfig | None = None,
) -> list[dict[str, Any]]:
    """Retrieve individual detected data quality issues ordered from newest to oldest."""
    _validate_limit(limit)
    db_config = config or load_database_config()
    issues_table = sql.Identifier(db_config.schema, "quality_issues")

    filters: list[tuple[sql.Composable, Any]] = []
    if table_name:
        filters.append((sql.SQL("table_name = %s"), table_name))
    if column_name:
        filters.append((sql.SQL("column_name = %s"), column_name))
    if issue_type:
        filters.append((sql.SQL("issue_type = %s"), issue_type))

    where_sql, params = _build_where_clause(filters)
    params.append(limit)

    query = sql.SQL(
        """
        SELECT
            issue_id,
            table_name,
            row_id,
            column_name,
            issue_type,
            detected_at
        FROM {issues_table}
        {where_sql}
        ORDER BY detected_at DESC, issue_id DESC
        LIMIT %s
        """
    ).format(issues_table=issues_table, where_sql=where_sql)

    return fetch_all(query, tuple(params), config=db_config)


def get_issue_summary(
    table_name: str | None = None,
    config: DatabaseConfig | None = None,
) -> list[dict[str, Any]]:
    """Aggregate detected issues by table, column, and issue type."""
    db_config = config or load_database_config()
    issues_table = sql.Identifier(db_config.schema, "quality_issues")

    filters: list[tuple[sql.Composable, Any]] = []
    if table_name:
        filters.append((sql.SQL("table_name = %s"), table_name))

    where_sql, params = _build_where_clause(filters)

    query = sql.SQL(
        """
        SELECT
            table_name,
            column_name,
            issue_type,
            COUNT(*) AS issue_count,
            MIN(detected_at) AS first_detected_at,
            MAX(detected_at) AS last_detected_at
        FROM {issues_table}
        {where_sql}
        GROUP BY table_name, column_name, issue_type
        ORDER BY issue_count DESC, table_name ASC, column_name ASC
        """
    ).format(issues_table=issues_table, where_sql=where_sql)

    return fetch_all(query, tuple(params), config=db_config)


# Registry of read-only tools ready to expose to OpenAI function calling later.
AVAILABLE_TOOLS: dict[str, Callable[..., list[dict[str, Any]]]] = {
    "get_table_summaries": get_table_summaries,
    "get_quality_metrics": get_quality_metrics,
    "get_detected_issues": get_detected_issues,
    "get_issue_summary": get_issue_summary,
}
