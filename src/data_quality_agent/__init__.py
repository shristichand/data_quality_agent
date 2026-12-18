"""Data Quality Agent package with read-only PostgreSQL tools and OpenAI agent."""

from data_quality_agent.agent import (
    AgentError,
    DataQualityAgent,
    build_openai_tools,
    execute_tool_call,
)
from data_quality_agent.cli import main
from data_quality_agent.tools import (
    AVAILABLE_TOOLS,
    get_detected_issues,
    get_issue_summary,
    get_quality_metrics,
    get_table_summaries,
)

__all__ = [
    "AVAILABLE_TOOLS",
    "AgentError",
    "DataQualityAgent",
    "build_openai_tools",
    "execute_tool_call",
    "get_detected_issues",
    "get_issue_summary",
    "get_quality_metrics",
    "get_table_summaries",
    "main",
]
