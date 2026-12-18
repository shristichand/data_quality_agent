"""Tests for configuration validation, read-only enforcement, and DB tools."""

import psycopg
import pytest

from data_quality_agent.config import DatabaseConfig, load_database_config
from data_quality_agent.db import get_readonly_connection
from data_quality_agent.tools import (
    AVAILABLE_TOOLS,
    get_detected_issues,
    get_issue_summary,
    get_quality_metrics,
    get_table_summaries,
)


def test_load_database_config_missing_required_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing PGDATABASE or PGUSER should raise a clear ValueError."""
    monkeypatch.delenv("PGDATABASE", raising=False)
    monkeypatch.delenv("PGUSER", raising=False)

    with pytest.raises(ValueError, match="PGDATABASE"):
        load_database_config(load_env=False)


def test_database_config_masks_password_in_repr() -> None:
    """repr(DatabaseConfig) should never expose the database password."""
    cfg = DatabaseConfig(
        host="localhost",
        port=5432,
        dbname="data_quality_profiler",
        user="siru",
        password="super-secret-password",
    )
    assert "super-secret-password" not in repr(cfg)


def test_invalid_limit_raises_value_error() -> None:
    """Tools reject out-of-range limits before touching the database."""
    with pytest.raises(ValueError, match="limit"):
        get_quality_metrics(limit=0)
    with pytest.raises(ValueError, match="limit"):
        get_detected_issues(limit=1000)


def test_readonly_connection_blocks_writes() -> None:
    """PostgreSQL must reject any write statement on the read-only connection."""
    with get_readonly_connection() as conn:
        with conn.cursor() as cur:
            with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
                cur.execute("CREATE TEMP TABLE should_fail (id int)")


def test_get_table_summaries_returns_dq_tables() -> None:
    """Table summaries include the expected tables and column metadata."""
    summaries = get_table_summaries()
    table_names = {row["table_name"] for row in summaries}

    assert {"customers", "orders", "products", "quality_issues", "quality_metrics"} <= table_names
    for row in summaries:
        assert row["column_count"] > 0
        assert isinstance(row["columns"], list)


def test_get_quality_metrics_filters_by_table_and_threshold() -> None:
    """Quality metrics tool supports table and max_quality_percentage filters."""
    all_metrics = get_quality_metrics(limit=50)
    assert len(all_metrics) > 0

    customer_metrics = get_quality_metrics(table_name="customers")
    assert customer_metrics
    assert all(m["table_name"] == "customers" for m in customer_metrics)

    low_metrics = get_quality_metrics(max_quality_percentage=80.0)
    assert low_metrics
    assert all(m["quality_percentage"] <= 80.0 for m in low_metrics)


def test_get_detected_issues_and_summary() -> None:
    """Detected issues and issue summary return consistent results."""
    issues = get_detected_issues(table_name="customers", limit=20)
    assert issues
    assert all(issue["table_name"] == "customers" for issue in issues)

    summary = get_issue_summary(table_name="customers")
    assert summary
    assert sum(item["issue_count"] for item in summary) == len(issues)


def test_tool_registry_contains_all_read_only_tools() -> None:
    """Tool registry exposes all expected tool functions by name."""
    assert set(AVAILABLE_TOOLS) == {
        "get_table_summaries",
        "get_quality_metrics",
        "get_detected_issues",
        "get_issue_summary",
    }
