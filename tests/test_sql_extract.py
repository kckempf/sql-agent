"""_extract_sql cleans up the one common shape we still see from supported
models: SQL wrapped in a markdown code fence. For everything else we assume
the model followed "output only SQL"; bad output reaches the executor and
fails with a clear error, triggering the retry loop."""
from __future__ import annotations

from sql_agent.graph import _extract_sql


def test_plain_sql_unchanged() -> None:
    sql = "SELECT name FROM countries WHERE iso3 = 'JPN';"
    assert _extract_sql(sql) == sql


def test_strips_full_markdown_fence() -> None:
    raw = "```sql\nSELECT 1;\n```"
    assert _extract_sql(raw) == "SELECT 1;"


def test_strips_fence_without_language() -> None:
    raw = "```\nSELECT 1;\n```"
    assert _extract_sql(raw) == "SELECT 1;"


def test_unfenced_non_sql_passes_through() -> None:
    """Bad model output gets passed to SQLite which produces a clear error;
    we don't try to salvage prose-around-SQL — that's a model-quality problem,
    not a parsing problem."""
    raw = "I don't know how to answer that."
    assert _extract_sql(raw) == raw
