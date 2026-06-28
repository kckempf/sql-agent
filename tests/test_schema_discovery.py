"""Exercises the schema-discovery tool loop in graph._discover_schema.

The graph tests in test_graph.py pre-seed `discovered_schema` to bypass the
tool loop and use FakeListChatModel for plain-text response sequences. This
file fakes a tool-calling LLM directly to cover the actual production path:
model asks for tables → executes tool → model asks for schemas → executes
tool → model writes a plan."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_community.utilities import SQLDatabase
from langchain_core.messages import AIMessage

from sql_agent.graph import _discover_schema, _strip_sample_rows
from sql_agent.prompts import build_glossary


# Stable test-only glossary built from a tiny indicator subset — keeps these
# tests independent of any retriever and shielded from changes to the
# canonical indicator list.
_TEST_GLOSSARY = build_glossary([
    {"code": "SP.DYN.LE00.IN", "name": "Life expectancy at birth (years)", "topic": "Demographics"},
])


class FakeToolCallingChatModel:
    """Minimal fake: emits a scripted sequence of AIMessages, supports bind_tools."""

    def __init__(self, responses: list[AIMessage]):
        self.responses = list(responses)
        self.invocations: list[Any] = []

    def bind_tools(self, tools: list) -> "FakeToolCallingChatModel":
        self.bound_tools = tools
        return self

    def invoke(self, messages: Any) -> AIMessage:
        self.invocations.append(messages)
        if not self.responses:
            raise RuntimeError("FakeToolCallingChatModel exhausted")
        return self.responses.pop(0)


def test_strip_sample_rows_removes_info_tool_blocks() -> None:
    """InfoSQLDatabaseTool appends `/* 3 rows from X table: ... */` after each
    CREATE TABLE. We strip these before passing the schema to SQL-writing
    prompts where samples are bloat."""
    raw = """\
CREATE TABLE countries (
    id INTEGER PRIMARY KEY,
    iso3 TEXT NOT NULL
);

/*
3 rows from countries table:
id\tiso3\tname
1\tABW\tAruba
2\tAFG\tAfghanistan
*/

CREATE TABLE indicators (
    id INTEGER PRIMARY KEY,
    code TEXT NOT NULL
);"""
    stripped = _strip_sample_rows(raw)
    assert "CREATE TABLE countries" in stripped
    assert "CREATE TABLE indicators" in stripped
    assert "rows from countries" not in stripped
    assert "ABW" not in stripped
    assert "\n\n\n" not in stripped


def test_strip_sample_rows_handles_empty_input() -> None:
    assert _strip_sample_rows("") == ""
    assert _strip_sample_rows("just a plain schema") == "just a plain schema"


def test_discover_schema_runs_tool_loop(built_db: Path) -> None:
    """Happy path: list_tables → schema(tables) → plan."""
    db = SQLDatabase.from_uri(f"sqlite:///{built_db}")

    llm = FakeToolCallingChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "sql_db_list_tables", "args": {"tool_input": ""}, "id": "c1"}],
            ),
            AIMessage(
                content="",
                tool_calls=[{"name": "sql_db_schema",
                             "args": {"table_names": "countries, indicators, observations"},
                             "id": "c2"}],
            ),
            AIMessage(content="JOIN observations to indicators on SP.DYN.LE00.IN, then to countries."),
        ]
    )

    schema_notes, scratchpad = _discover_schema(
        llm=llm,
        db=db,
        question="Which country had the highest life expectancy in 2020?",
        glossary=_TEST_GLOSSARY,
    )

    assert "sql_db_list_tables" in schema_notes
    assert "sql_db_schema" in schema_notes
    assert "CREATE TABLE countries" in schema_notes
    assert "CREATE TABLE indicators" in schema_notes
    assert any("SP.DYN.LE00.IN" in line for line in scratchpad)
    assert len(llm.invocations) == 3


def test_discover_schema_budget_bound(built_db: Path) -> None:
    """If the model never produces a plan, the loop terminates at the budget
    cap (MAX_DISCOVERY_TOOL_CALLS) instead of spinning forever. The plan
    string is empty and the query node will handle the empty planning notes."""
    db = SQLDatabase.from_uri(f"sqlite:///{built_db}")

    # All responses are tool calls; the model never decides to plan.
    llm = FakeToolCallingChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[{"name": "sql_db_list_tables",
                             "args": {"tool_input": ""},
                             "id": f"c{i}"}],
            )
            for i in range(20)
        ]
    )

    schema_notes, scratchpad = _discover_schema(
        llm=llm, db=db, question="anything", glossary=_TEST_GLOSSARY
    )

    # Loop bounded at MAX_DISCOVERY_TOOL_CALLS (currently 6).
    assert len(llm.invocations) <= 6
    # Plan line still appears in the scratchpad (empty string is fine).
    assert any(line.startswith("[think] ") for line in scratchpad)
