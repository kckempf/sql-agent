"""LangGraph state machine: think → query → answer, with bounded retry.

The `think` node uses schema-introspection tools (sql_db_list_tables,
sql_db_schema) to discover what the database looks like before planning. This
is the production pattern — for any non-trivial schema, inlining all tables
into the prompt is expensive and noisy. The first think call runs the tool
loop; subsequent retries reuse the cached `discovered_schema` so we don't
re-introspect on every attempt.

Every node delegates its LLM call to the injected `llm`, so tests can wire up
a fake model and exercise the topology without touching the network."""
from __future__ import annotations

import operator
import re
from typing import Annotated, Any, Callable, TypedDict

from langchain_community.tools.sql_database.tool import (
    InfoSQLDatabaseTool,
    ListSQLDatabaseTool,
    QuerySQLCheckerTool,
)
from langchain_community.utilities import SQLDatabase
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from .prompts import (
    ANSWER_PROMPT,
    DOMAIN_GLOSSARY,
    QUERY_CHECK_TEMPLATE,
    QUERY_PROMPT,
    THINK_PLAIN_PROMPT,
    THINK_PROMPT,
    THINK_RETRY_PROMPT,
)


MAX_RETRIES = 2
MAX_DISCOVERY_TOOL_CALLS = 6  # safety bound on the schema-discovery sub-loop

# Per-node temperature. The base llm (build_llm) is temperature=0 because the
# dominant workload is structured output — tool-call JSON, SQL, the checker's
# rewrite-or-echo decision — where sampling diversity is pure noise. The
# answer node bumps up modestly via .bind(): the rows are already in hand by
# then, so a bit of sampling helps the NL reply read like prose instead of a
# court transcript without affecting correctness.
ANSWER_TEMPERATURE = 0.4


# Strips `/* N rows from <table> table: ... */` blocks that InfoSQLDatabaseTool
# appends after each CREATE TABLE. Sample rows help the planner judge data
# shape but bloat the SQL-writer's prompt with redundant content.
_SAMPLE_ROWS_RE = re.compile(r"/\*\s*\d+\s+rows from .*?\*/", re.DOTALL)


def _strip_sample_rows(schema_blob: str) -> str:
    if not schema_blob:
        return schema_blob
    stripped = _SAMPLE_ROWS_RE.sub("", schema_blob)
    return re.sub(r"\n{3,}", "\n\n", stripped).rstrip()


class AgentState(TypedDict, total=False):
    question: str
    scratchpad: Annotated[list[str], operator.add]
    discovered_schema: str | None  # populated by the first think() call
    sql: str | None
    rows: str | None
    error: str | None
    answer: str | None
    retries: int


def _extract_sql(raw: str) -> str:
    """Strip a wrapping ```sql / ``` markdown fence if present.

    Supported models follow "output only SQL" — we just clean up the one
    common deviation (fenced output) and pass through everything else. If a
    model emits non-SQL prose, the executor will surface a clear error and
    the retry loop kicks in."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _schema_tools(db: SQLDatabase) -> list[BaseTool]:
    return [ListSQLDatabaseTool(db=db), InfoSQLDatabaseTool(db=db)]


def _discover_schema(
    llm: BaseChatModel, db: SQLDatabase, question: str
) -> tuple[str, list[str]]:
    """Tool-call sub-loop: the model invokes list_tables / sql_db_schema as
    needed, then emits a plan in text. Bounded by MAX_DISCOVERY_TOOL_CALLS as
    a safety net — capable models converge within 2-3 turns.

    Returns (discovered_schema_blob, scratchpad_lines)."""
    tools = _schema_tools(db)
    tool_map = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages: list = [
        SystemMessage(content=THINK_PROMPT.format(glossary=DOMAIN_GLOSSARY)),
        HumanMessage(content=question),
    ]
    scratchpad: list[str] = []
    discovered: list[str] = []
    plan_text = ""

    for _ in range(MAX_DISCOVERY_TOOL_CALLS):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            plan_text = response.content
            break

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            scratchpad.append(f"[think] tool: {name}({args})")
            try:
                result_str = str(tool_map[name].invoke(args))
            except Exception as exc:
                result_str = f"tool error: {exc}"
            discovered.append(f"-- {name}({args})\n{result_str}")
            messages.append(ToolMessage(content=result_str, tool_call_id=tc["id"]))

    scratchpad.append(f"[think] {plan_text}")
    return "\n\n".join(discovered), scratchpad


def _plan_with_schema(
    llm: BaseChatModel,
    question: str,
    schema_notes: str,
) -> list[str]:
    """Plan with cached schema and no error context (initial plan, tool-loop skipped)."""
    msgs: list = [
        SystemMessage(content=THINK_PLAIN_PROMPT.format(
            glossary=DOMAIN_GLOSSARY,
            schema_notes=schema_notes,
        )),
        HumanMessage(content=question),
    ]
    response = llm.invoke(msgs)
    return [f"[think] {response.content}"]


def _replan(
    llm: BaseChatModel,
    state: AgentState,
    schema_notes: str,
) -> list[str]:
    """Retry path: re-plan with the discovered schema + previous error in context."""
    prompt = THINK_RETRY_PROMPT.format(
        glossary=DOMAIN_GLOSSARY,
        schema_notes=_strip_sample_rows(schema_notes),
        previous_sql=state.get("sql") or "(none)",
        previous_error=state.get("error") or "(none)",
    )
    msgs: list = [
        SystemMessage(content=prompt),
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(msgs)
    return [f"[think] {response.content}"]


def _think(state: AgentState, llm: BaseChatModel, db: SQLDatabase) -> dict[str, Any]:
    schema_notes = state.get("discovered_schema")
    if not schema_notes:
        # Initial call, no cached schema → discover via tool loop
        schema_notes, scratchpad = _discover_schema(llm, db, state["question"])
        return {
            "discovered_schema": schema_notes,
            "scratchpad": scratchpad,
            "error": None,
            "retries": state.get("retries", 0),
        }
    if state.get("error"):
        # Retry after SQL failure
        scratchpad = _replan(llm, state, schema_notes)
    else:
        # Pre-seeded schema, no failure — straight plan (test path, mostly)
        scratchpad = _plan_with_schema(llm, state["question"], schema_notes)
    return {
        "scratchpad": scratchpad,
        "error": None,
        "retries": state.get("retries", 0),
    }


def _check_sql(llm: BaseChatModel, db: SQLDatabase, sql: str, schema_notes: str) -> str:
    """Run the SQL through a schema- and dialect-aware LLM linter before execution.

    Catches three classes of issues: SQLite functions that don't exist (CORR
    etc.), classic SQL mistakes (NOT IN with NULL, etc.), and column-name
    hallucinations against the actual schema. Extra LLM call per attempt, but
    cheaper than a failed execution + retry. Returns the possibly-corrected SQL.

    We pre-substitute the schema into the template (via the __SCHEMA__ marker)
    so LangChain's prompt engine sees only its own {query}/{dialect} placeholders."""
    template = QUERY_CHECK_TEMPLATE.replace(
        "__SCHEMA__",
        _strip_sample_rows(schema_notes) or "(schema not available)",
    )
    checker = QuerySQLCheckerTool(db=db, llm=llm, template=template)
    raw = checker.invoke({"query": sql})
    return _extract_sql(raw)


def _query(state: AgentState, llm: BaseChatModel, db: SQLDatabase) -> dict[str, Any]:
    planning = "\n".join(state.get("scratchpad", [])) or "(no planning notes)"
    discovered = state.get("discovered_schema") or ""
    msgs: list = [
        SystemMessage(content=QUERY_PROMPT.format(
            glossary=DOMAIN_GLOSSARY,
            schema_notes=_strip_sample_rows(discovered) or "(none — schema not discovered)",
            planning=planning,
        )),
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(msgs)
    sql = _extract_sql(response.content)
    checked = _check_sql(llm, db, sql, discovered)
    scratchpad = [f"[query] {sql}"]
    if checked.strip() != sql.strip():
        scratchpad.append(f"[check] rewrote → {checked}")

    try:
        rows = db.run(checked)
        return {
            "sql": checked,
            "rows": rows,
            "error": None,
            "scratchpad": scratchpad + [f"[result] {str(rows)[:200]}"],
        }
    except Exception as exc:
        return {
            "sql": checked,
            "error": str(exc),
            "retries": state.get("retries", 0) + 1,
            "scratchpad": scratchpad + [f"[error] {exc}"],
        }


def _answer(state: AgentState, llm: Runnable) -> dict[str, Any]:
    context = (
        f"Question: {state['question']}\n"
        f"SQL: {state.get('sql') or '(none)'}\n"
        f"Result: {state.get('rows') or '(no rows)'}\n"
        f"Error: {state.get('error') or 'none'}\n"
    )
    msgs: list = [
        SystemMessage(content=ANSWER_PROMPT),
        HumanMessage(content=context),
    ]
    response = llm.invoke(msgs)
    return {"answer": response.content}


def _should_retry(state: AgentState) -> str:
    if state.get("error") and state.get("retries", 0) < MAX_RETRIES:
        return "think"
    return "answer"


def build_graph(llm: BaseChatModel, db: SQLDatabase) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a compiled langgraph runnable.

    Call sites: `graph.invoke({"question": "..."})` — all other state fields
    default to None / [] / 0 inside the nodes. Pre-seeding `discovered_schema`
    in the input state skips the introspection loop (useful for tests)."""
    # Bind a per-node temperature only on the answer node — see
    # ANSWER_TEMPERATURE comment above. `.bind()` returns a RunnableBinding
    # that forwards the kwarg on every .invoke(); think/query/checker keep
    # the base llm at temperature=0.
    answer_llm = llm.bind(temperature=ANSWER_TEMPERATURE)

    g: StateGraph = StateGraph(AgentState)
    g.add_node("think", lambda s: _think(s, llm, db))
    g.add_node("query", lambda s: _query(s, llm, db))
    g.add_node("answer", lambda s: _answer(s, answer_llm))

    g.add_edge(START, "think")
    g.add_edge("think", "query")
    g.add_conditional_edges("query", _should_retry, {"think": "think", "answer": "answer"})
    g.add_edge("answer", END)

    return g.compile()
