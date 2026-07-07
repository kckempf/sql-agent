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

from langchain_community.tools import QuerySQLDatabaseTool
from langchain_community.tools.sql_database.tool import (
    InfoSQLDatabaseTool,
    ListSQLDatabaseTool,
    QuerySQLCheckerTool,
)
from langchain_community.utilities import SQLDatabase
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.graph import END, START, StateGraph

from .observability import get_logger, tracer
from .safe_sql import SQLValidationError, execute_safely
from .prompts import (
    ANSWER_PROMPT,
    QUERY_CHECK_TEMPLATE,
    QUERY_PROMPT,
    THINK_PLAIN_PROMPT,
    THINK_PROMPT,
    THINK_RETRY_PROMPT,
    build_glossary,
)
from .retrieval import IndicatorRetriever


log = get_logger(__name__)


RETRIEVAL_TOP_K = 8


MAX_RETRIES = 2
MAX_DISCOVERY_TOOL_CALLS = 6  # safety bound on the schema-discovery sub-loop
# The query-node loop has to fit: 1–2 probes (data-shape verification),
# optionally one checker pass, and the commit.
MAX_QUERY_TOOL_CALLS = 8
# Cap on probes within a single _query invocation, separate from the loop
# bound above. Capping probes at 5 and returning a "commit
# now" message past the cap forces a commit on best understanding rather
# than research-without-end.
MAX_PROBES = 5
# Probes are scratch for the model, not the final answer — cap rows tighter
# than the commit cap (which inherits safe_sql.DEFAULT_MAX_ROWS = 1000). 50
# is plenty for "does this country have data for this indicator? what years?"
# verification, and keeps probe results from bloating the next-turn prompt.
PROBE_MAX_ROWS = 50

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
    # Top-k catalog matches for `question`, populated once on the first
    # think() pass when a retriever is wired in. Reused across retries so
    # we don't re-embed on every pass. None means "no retriever — fall back
    # to the full hand-written glossary."
    retrieved_indicators: list[dict] | None
    sql: str | None
    rows: str | None
    error: str | None
    answer: str | None
    retries: int


def _glossary_from_state(state: "AgentState") -> str:
    """Render the glossary for the current state's retrieved indicators.

    `retrieved_indicators` is set on the first think pass and reused across
    retries. It MUST be populated by the time any caller asks for the
    glossary — _think runs first in the graph and is responsible for that.
    Centralizing the read here keeps the four call sites consistent."""
    retrieved = state.get("retrieved_indicators")
    if not retrieved:
        # Programmer error: the graph wasn't built with a retriever, or
        # _think didn't populate state before a downstream node ran. Either
        # way the glossary can't be rendered — fail loud rather than
        # silently emit a degraded prompt.
        raise ValueError(
            "_glossary_from_state requires retrieved_indicators on state; "
            "build_graph must be called with a retriever"
        )
    return build_glossary(retrieved)


def _schema_tools(db: SQLDatabase) -> list[BaseTool]:
    return [ListSQLDatabaseTool(db=db), InfoSQLDatabaseTool(db=db)]


def _discover_schema(
    llm: BaseChatModel, db: SQLDatabase, question: str, glossary: str
) -> tuple[str, list[str]]:
    """Tool-call sub-loop: the model invokes list_tables / sql_db_schema as
    needed, then emits a plan in text. Bounded by MAX_DISCOVERY_TOOL_CALLS as
    a safety net — capable models converge within 2-3 turns.

    Returns (discovered_schema_blob, scratchpad_lines)."""
    tools = _schema_tools(db)
    tool_map = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    messages: list = [
        SystemMessage(content=THINK_PROMPT.format(glossary=glossary)),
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
    glossary: str,
) -> list[str]:
    """Plan with cached schema and no error context (initial plan, tool-loop skipped)."""
    msgs: list = [
        SystemMessage(content=THINK_PLAIN_PROMPT.format(
            glossary=glossary,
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
    glossary: str,
) -> list[str]:
    """Retry path: re-plan with the discovered schema + previous error in context."""
    prompt = THINK_RETRY_PROMPT.format(
        glossary=glossary,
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


def _think(
    state: AgentState,
    llm: BaseChatModel,
    db: SQLDatabase,
    retriever: IndicatorRetriever,
) -> dict[str, Any]:
    # Span attributes are set after the work so we can record whether this
    # pass took the discover / replan / plan branch — useful for telling
    # "first pass cost" from "retry cost" in the trace UI.
    with tracer.start_as_current_span("agent.think") as span:
        span.set_attribute("agent.node", "think")
        span.set_attribute("agent.retries", state.get("retries", 0))
        # Belt-and-braces: also set langfuse.trace.name here so the trace
        # gets a name even if yallmap's spans reach Langfuse before agent.ask
        # (the root span, which only closes at end of question). Langfuse
        # commits trace-level metadata from the first-arriving span with the
        # given trace_id — think closes ~1-2s in, well before agent.ask.
        # session.id is already provided from the yallmap side (propagated via
        # x-session-id header, which yallmap attaches to its span attributes),
        # so we don't need to also set it here.
        span.set_attribute("langfuse.trace.name", state["question"])

        # Populate retrieved_indicators once on the first pass through think.
        # Subsequent retries reuse it from state — no point re-embedding the
        # same question multiple times across retries.
        retrieved = state.get("retrieved_indicators")
        if retrieved is None:
            retrieved = retriever.retrieve(state["question"], k=RETRIEVAL_TOP_K)
            span.set_attribute("agent.retrieval.k", len(retrieved))
        effective_state = {**state, "retrieved_indicators": retrieved}
        glossary = _glossary_from_state(effective_state)

        schema_notes = state.get("discovered_schema")
        if not schema_notes:
            # Initial call, no cached schema → discover via tool loop
            span.set_attribute("agent.think.branch", "discover")
            schema_notes, scratchpad = _discover_schema(
                llm, db, state["question"], glossary
            )
            return {
                "discovered_schema": schema_notes,
                "retrieved_indicators": retrieved,
                "scratchpad": scratchpad,
                "error": None,
                "retries": state.get("retries", 0),
            }
        if state.get("error"):
            # Retry after SQL failure
            span.set_attribute("agent.think.branch", "replan")
            scratchpad = _replan(llm, state, schema_notes, glossary)
        else:
            # Pre-seeded schema, no failure — straight plan (test path, mostly)
            span.set_attribute("agent.think.branch", "plan")
            scratchpad = _plan_with_schema(llm, state["question"], schema_notes, glossary)
        return {
            "retrieved_indicators": retrieved,
            "scratchpad": scratchpad,
            "error": None,
            "retries": state.get("retries", 0),
        }


def _make_probe_tool(db: SQLDatabase) -> StructuredTool:
    """The pre-commit data-shape verification tool. Runs a read-only SELECT
    via execute_safely (same allowlist + caps + cell sanitization as the
    commit path) and returns the rows back as a ToolMessage that feeds the
    model's next turn.

    Tighter row cap (PROBE_MAX_ROWS) than the commit path: probes are for
    "does this country have data for this indicator? what years?" — 50 rows
    is plenty, and keeps the result from bloating the next-turn prompt.

    The model can call this freely inside the query node's tool-call sub-loop
    BEFORE committing sql_db_query. Probes don't terminate the loop; only
    sql_db_query does. Closes the failure mode where the model
    couldn't tell whether 0 rows meant name mismatch or indicator gap and
    had no way to find out without burning the commit slot."""
    def probe(query: str) -> str:
        # Same safety layer as the commit path — read-only URI + sqlglot
        # allowlist + row/timeout caps + cell sanitization. A probe can't
        # accidentally write or run a runaway.
        result = execute_safely(db, query, max_rows=PROBE_MAX_ROWS)
        return str(result)

    return StructuredTool.from_function(
        func=probe,
        name="sql_db_probe",
        description=(
            "Run a read-only SELECT to verify uncertain data conditions BEFORE "
            "committing the final query. Returns rows as a tool message so you "
            "can read them on your next turn. Probes do NOT go to the answer "
            "node — they're scratch space for you. Use freely when unsure of: "
            "country names ('SELECT name FROM countries WHERE name LIKE \\'%X%\\''), "
            "indicator coverage ('SELECT COUNT(*) FROM observations o JOIN "
            "indicators i ON i.id = o.indicator_id WHERE i.code = \\'...\\' AND "
            "o.country_id = ...'), or year populations. After probing, commit "
            "the analytical query via sql_db_query."
        ),
    )


def _query_tools(
    llm: BaseChatModel, db: SQLDatabase, schema_notes: str
) -> dict[str, BaseTool]:
    """The three tools bound inside _query.

    - sql_db_probe: read-only SELECT for pre-commit data verification.
      Returns rows as a ToolMessage that the model reads on the next turn;
      does NOT terminate the query loop. Use freely.
    - sql_db_query_checker: schema-aware LLM linter. Optional for the model
      to call; catches dialect issues (CORR, STDDEV), classic SQL mistakes
      (NOT IN with NULL), and column-name hallucinations against the schema.
      We pre-substitute schema into the template via the __SCHEMA__ marker.
    - sql_db_query: how the model commits the final SQL. We bind it for the
      structured-argument channel (tc['args']['query']) — guaranteed clean
      SQL because it's a typed JSON field, not free-form text. We don't
      actually invoke this tool; on receipt, we extract the query and run
      it ourselves so the error boundary is under our control (lets us
      surface execution errors into state['error'] for the retry loop)."""
    checker_template = QUERY_CHECK_TEMPLATE.replace(
        "__SCHEMA__",
        _strip_sample_rows(schema_notes) or "(schema not available)",
    )
    return {
        "sql_db_probe": _make_probe_tool(db),
        "sql_db_query_checker": QuerySQLCheckerTool(
            db=db, llm=llm, template=checker_template
        ),
        "sql_db_query": QuerySQLDatabaseTool(db=db),
    }


def _query(state: AgentState, llm: BaseChatModel, db: SQLDatabase) -> dict[str, Any]:
    """Tool-call sub-loop. Mirrors _discover_schema's structure: bind tools,
    invoke, dispatch on tool_calls. Loop exits when the model calls
    sql_db_query (final SQL) or when the call budget is exhausted.

    This is the canonical LangGraph SQL pattern — the SQL arrives via a
    typed tool-call argument, so models that mix prose with SQL (qwen
    variants) can't contaminate the executed string."""
    # All early returns below run *inside* this span — the with-block
    # contains the whole node body. Attributes are set at the end so the
    # final span captures the actual outcome (sql, error, or budget bust).
    with tracer.start_as_current_span("agent.query") as span:
        span.set_attribute("agent.node", "query")
        span.set_attribute("agent.retries", state.get("retries", 0))
        return _query_body(state, llm, db, span)


def _query_body(state: AgentState, llm: BaseChatModel, db: SQLDatabase, span: Any) -> dict[str, Any]:
    """Inner body of _query so the with-block stays readable. `span` is the
    active agent.query span — attributes get set here as outcome becomes known."""
    planning = "\n".join(state.get("scratchpad", [])) or "(no planning notes)"
    discovered = state.get("discovered_schema") or ""

    tools_by_name = _query_tools(llm, db, discovered)
    llm_with_tools = llm.bind_tools(list(tools_by_name.values()))

    msgs: list = [
        SystemMessage(content=QUERY_PROMPT.format(
            glossary=_glossary_from_state(state),
            schema_notes=_strip_sample_rows(discovered) or "(none — schema not discovered)",
            planning=planning,
        )),
        HumanMessage(content=state["question"]),
    ]
    scratchpad: list[str] = []
    sql: str | None = None
    # Probes accumulate across iterations of the loop below. Past MAX_PROBES,
    # further probe calls are refused with a "commit now" tool message so the
    # model stops exploring and ships its best understanding.
    probe_count = 0

    for _ in range(MAX_QUERY_TOOL_CALLS):
        response = llm_with_tools.invoke(msgs)
        msgs.append(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        # The model emitted prose instead of a tool call — treat as a soft
        # failure that goes back through the retry loop. The think node will
        # re-plan with the original question (no SQL error to feed back).
        if not tool_calls:
            scratchpad.append(f"[query] no tool call: {response.content[:200]}")
            span.set_attribute("agent.query.outcome", "no_tool_call")
            return {
                "sql": None,
                "error": "model returned no tool call (expected sql_db_query)",
                "retries": state.get("retries", 0) + 1,
                "scratchpad": scratchpad,
            }

        # If any of this turn's tool calls is the commit, use it. A model can
        # call the checker and the query tool in one turn — we honor the SQL
        # commit and skip executing other side calls.
        commit = next((tc for tc in tool_calls if tc["name"] == "sql_db_query"), None)
        if commit:
            sql = commit["args"].get("query")
            scratchpad.append(f"[query] {sql}")
            break

        # No commit yet — process the side calls (sql_db_query_checker for
        # linting, sql_db_probe for data-shape verification) and feed results
        # back so the model can refine on the next turn.
        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args") or {}
            if name == "sql_db_probe":
                probe_count += 1
                if probe_count > MAX_PROBES:
                    # Past the cap — refuse and prompt the model to commit
                    # on what it's learned. The refusal lands as a normal
                    # ToolMessage so the model can read it on the next turn
                    # and shift to sql_db_query.
                    result = (
                        f"probe budget exhausted ({MAX_PROBES} probes already "
                        "used). Commit your best understanding via sql_db_query "
                        "now — further probes will be refused."
                    )
                    scratchpad.append(f"[probe] budget exhausted at {probe_count}; refusing further probes")
                    msgs.append(ToolMessage(content=result, tool_call_id=tc["id"]))
                    continue
            tool = tools_by_name.get(name)
            try:
                result = "unknown tool" if tool is None else str(tool.invoke(args))
            except Exception as exc:  # noqa: BLE001
                result = f"tool error: {exc}"
            # Probes and checker calls are both "scratch" — distinguish them
            # in the scratchpad so post-hoc trace reading shows the
            # exploration shape clearly.
            label = "probe" if name == "sql_db_probe" else "check"
            scratchpad.append(f"[{label}] {name}({args}) → {result[:200]}")
            msgs.append(ToolMessage(content=result, tool_call_id=tc["id"]))

    if not sql:
        span.set_attribute("agent.query.outcome", "tool_budget_exhausted")
        return {
            "sql": None,
            "error": "model exceeded tool budget without calling sql_db_query",
            "retries": state.get("retries", 0) + 1,
            "scratchpad": scratchpad,
        }

    span.set_attribute("agent.sql", sql)
    try:
        result = execute_safely(db, sql)
        rows = str(result)
        # A valid SQL that returns zero rows is the "I picked the wrong
        # indicator/filter" failure mode — most often, the model chose an
        # indicator the question's country doesn't report (e.g. literacy for
        # the US, which WDI doesn't track for high-income countries). Treat
        # it as a soft retry trigger so the think node gets to try a
        # different indicator. Without this, the agent answers "no data"
        # honestly but unhelpfully when a sibling indicator would have
        # worked.
        if not result.rows:
            # Post-probe-tool, the canonical recovery for an empty commit is
            # "use sql_db_probe to verify before re-committing." This message
            # resolves what was a probe-vs-retry overlap: both were fixes for
            # the same data-shape uncertainty. Point the model at the probe
            # tool by name so the retry round uses it instead of guessing
            msg = (
                "query returned 0 rows. Before re-committing, use sql_db_probe "
                "to investigate: count observations to verify the indicator has "
                "data for this country, list populated years to find a usable "
                "range, or look up the entity by iso3 / LIKE if the name might "
                "be wrong. If probing shows the indicator has no coverage for "
                "this country, pick a sibling indicator from the glossary "
                "instead of retrying the same one."
            )
            span.set_attribute("agent.query.outcome", "empty")
            span.set_attribute("agent.error", msg)
            return {
                "sql": sql,
                "rows": rows,
                "error": msg,
                "retries": state.get("retries", 0) + 1,
                "scratchpad": scratchpad + [f"[empty] {msg}"],
            }
        span.set_attribute("agent.query.outcome", "ok")
        return {
            "sql": sql,
            "rows": rows,
            "error": None,
            "scratchpad": scratchpad + [f"[result] {rows[:200]}"],
        }
    except SQLValidationError as exc:
        # Surface the validation reason distinctly so the retry loop's
        # think node knows this isn't a SQL bug — it's a forbidden
        # statement type. Different fix from a column-name typo.
        msg = f"SQL rejected by safety check: {exc}"
        span.set_attribute("agent.query.outcome", "validation_rejected")
        span.set_attribute("agent.error", msg)
        # Audit-worthy: a model emitted SQL the allowlist rejected. Worth a
        # log line independent of the span so a hostile-prompt sweep is
        # easy to grep for after the fact.
        log.warning("sql_validation_rejected", extra={"sql": sql, "reason": str(exc)})
        return {
            "sql": sql,
            "error": msg,
            "retries": state.get("retries", 0) + 1,
            "scratchpad": scratchpad + [f"[reject] {msg}"],
        }
    except Exception as exc:
        span.set_attribute("agent.query.outcome", "execution_error")
        span.set_attribute("agent.error", str(exc))
        log.warning("sql_execution_error", extra={"sql": sql, "error": str(exc)})
        return {
            "sql": sql,
            "error": str(exc),
            "retries": state.get("retries", 0) + 1,
            "scratchpad": scratchpad + [f"[error] {exc}"],
        }


def _answer(state: AgentState, llm: Runnable) -> dict[str, Any]:
    with tracer.start_as_current_span("agent.answer") as span:
        span.set_attribute("agent.node", "answer")
        span.set_attribute("agent.retries", state.get("retries", 0))
        span.set_attribute(
            "agent.answer.terminal_error", bool(state.get("error"))
        )

        # Row values are untrusted: a database cell can hold attacker-controlled
        # text in a real deployment. The <query_result> tags + the matching
        # instruction in ANSWER_PROMPT establish a data/instruction boundary the
        # model can rely on — paired with the cell-sanitization step in
        # safe_sql.execute_safely (strips control chars / bidi overrides), this
        # is the prompt-injection defense layer.
        rows = state.get("rows")
        rows_block = str(rows) if rows is not None else "(no rows)"
        context = (
            f"Question: {state['question']}\n"
            f"SQL: {state.get('sql') or '(none)'}\n"
            f"Result:\n<query_result>\n{rows_block}\n</query_result>\n"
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


def build_graph(
    llm: BaseChatModel,
    db: SQLDatabase,
    retriever: IndicatorRetriever,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a compiled langgraph runnable.

    Call sites: `graph.invoke({"question": "..."})` — all other state fields
    default to None / [] / 0 inside the nodes. Pre-seeding `discovered_schema`
    in the input state skips the introspection loop (useful for tests).

    `retriever` is required. Retrieval runs once on the first think pass and
    the result is cached in state for every subsequent node / retry — no
    re-embedding per pass. Tests use a stub retriever from conftest."""
    # Bind a per-node temperature only on the answer node — see
    # ANSWER_TEMPERATURE comment above. `.bind()` returns a RunnableBinding
    # that forwards the kwarg on every .invoke(); think/query/checker keep
    # the base llm at temperature=0.
    answer_llm = llm.bind(temperature=ANSWER_TEMPERATURE)

    g: StateGraph = StateGraph(AgentState)
    g.add_node("think", lambda s: _think(s, llm, db, retriever))
    g.add_node("query", lambda s: _query(s, llm, db))
    g.add_node("answer", lambda s: _answer(s, answer_llm))

    g.add_edge(START, "think")
    g.add_edge("think", "query")
    g.add_conditional_edges("query", _should_retry, {"think": "think", "answer": "answer"})
    g.add_edge("answer", END)

    return g.compile()
