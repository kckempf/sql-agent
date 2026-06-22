"""LangGraph state machine: think → query → answer, with bounded retry.

Every node delegates its LLM call to the injected `llm`, so tests can wire up
a `FakeListChatModel` and exercise the topology without touching the network.
The query node executes SQL against the injected `SQLDatabase` (langchain's
SQLAlchemy wrapper)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Callable, TypedDict

from langchain_community.utilities import SQLDatabase
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from .prompts import ANSWER_PROMPT, QUERY_PROMPT, SCHEMA_DESC, THINK_PROMPT


MAX_RETRIES = 2


class AgentState(TypedDict, total=False):
    question: str
    scratchpad: Annotated[list[str], operator.add]
    sql: str | None
    rows: str | None
    error: str | None
    answer: str | None
    retries: int


def _extract_sql(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        # drop the opening fence (e.g. ```sql) and the closing fence if present
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _think(state: AgentState, llm: BaseChatModel) -> dict[str, Any]:
    msgs: list = [
        SystemMessage(content=THINK_PROMPT.format(schema=SCHEMA_DESC)),
        HumanMessage(content=state["question"]),
    ]
    if state.get("error"):
        msgs.append(HumanMessage(
            content=f"The previous SQL attempt failed with: {state['error']}. "
                    "Reconsider which tables and columns to use."
        ))
    response = llm.invoke(msgs)
    return {
        "scratchpad": [f"[think] {response.content}"],
        "error": None,
        "retries": state.get("retries", 0),
    }


def _query(state: AgentState, llm: BaseChatModel, db: SQLDatabase) -> dict[str, Any]:
    planning = "\n".join(state.get("scratchpad", [])) or "(no planning notes)"
    msgs: list = [
        SystemMessage(content=QUERY_PROMPT.format(schema=SCHEMA_DESC, planning=planning)),
        HumanMessage(content=state["question"]),
    ]
    response = llm.invoke(msgs)
    sql = _extract_sql(response.content)

    try:
        rows = db.run(sql)
        return {
            "sql": sql,
            "rows": rows,
            "error": None,
            "scratchpad": [f"[query] {sql}", f"[result] {str(rows)[:200]}"],
        }
    except Exception as exc:
        return {
            "sql": sql,
            "error": str(exc),
            "retries": state.get("retries", 0) + 1,
            "scratchpad": [f"[query] {sql}", f"[error] {exc}"],
        }


def _answer(state: AgentState, llm: BaseChatModel) -> dict[str, Any]:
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
    default to None / [] / 0 inside the nodes."""
    g: StateGraph = StateGraph(AgentState)
    g.add_node("think", lambda s: _think(s, llm))
    g.add_node("query", lambda s: _query(s, llm, db))
    g.add_node("answer", lambda s: _answer(s, llm))

    g.add_edge(START, "think")
    g.add_edge("think", "query")
    g.add_conditional_edges("query", _should_retry, {"think": "think", "answer": "answer"})
    g.add_edge("answer", END)

    return g.compile()
