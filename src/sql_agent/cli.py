"""Interactive REPL — read a question, stream node outputs, print answer."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase

from .data import build_database
from .graph import build_graph
from .llm import build_llm
from .observability import get_logger, init_logging, init_telemetry, tracer
from .retrieval import IndicatorRetriever
from .safe_sql import read_only_uri


log = get_logger(__name__)


def _ensure_db() -> tuple[SQLDatabase, Path]:
    db_path = Path(os.getenv("SQL_AGENT_DB", "./data/wdi.db"))
    if not db_path.exists():
        log.info("building_database", extra={"db_path": str(db_path), "source": "data/wdi_raw.csv.gz"})
        build_database(db_path)
    # Agent connection is read-only — defense in depth on top of the
    # safe_sql allowlist. Build scripts use a separate write connection.
    return SQLDatabase.from_uri(read_only_uri(db_path)), db_path


def _build_retriever(db_path: Path) -> IndicatorRetriever:
    """Build the IndicatorRetriever. Embeds the indicator catalog via Ollama
    at startup (yallmap doesn't proxy embeddings yet — see yallmap#16). Ollama is now a hard prereq for the REPL."""
    log.info("building_retriever", extra={"backend": "ollama", "embed_endpoint": "/api/embed"})
    return IndicatorRetriever(db_path=db_path)


def main() -> int:
    load_dotenv()
    # init_logging first so the very first telemetry log line is structured.
    # init_telemetry must run before build_llm so HTTPXClientInstrumentor is
    # in place when the anthropic SDK's httpx client is constructed — a late
    # init wouldn't wrap the already-created client.
    init_logging()
    init_telemetry()
    db, db_path = _ensure_db()
    retriever = _build_retriever(db_path)
    llm, session_id = build_llm()
    graph = build_graph(llm=llm, db=db, retriever=retriever)

    print(f"sql-agent REPL — ask a question about the WDI dataset. Ctrl-D to exit.")
    print(f"[trace] session.id = {session_id}  (find this in Langfuse)\n")
    try:
        while True:
            try:
                question = input("> ").strip()
            except EOFError:
                print()
                return 0
            if not question:
                continue

            # Each question gets its own root span so the trace tree maps
            # 1:1 to "one question." session.id is set as an attribute so
            # Langfuse can group questions across a single REPL session.
            with tracer.start_as_current_span("agent.ask") as span:
                span.set_attribute("agent.question", question)
                span.set_attribute("session.id", session_id)
                # Langfuse's OTel ingestion doesn't auto-name traces from the
                # root span; set langfuse.trace.name explicitly so the trace
                # list shows the question instead of "unnamed trace". Same
                # for session — langfuse.session.id is the attribute the
                # Sessions view groups on.
                span.set_attribute("langfuse.trace.name", question)
                span.set_attribute("langfuse.session.id", session_id)
                seen = 0
                final: dict | None = None
                for chunk in graph.stream({"question": question}, stream_mode="values"):
                    final = chunk
                    pad = chunk.get("scratchpad", [])
                    while seen < len(pad):
                        print(pad[seen])
                        seen += 1
                if final and final.get("answer"):
                    span.set_attribute("agent.retries", final.get("retries", 0))
                    span.set_attribute(
                        "agent.terminal_error", bool(final.get("error"))
                    )

            if final and final.get("answer"):
                print(f"\n{final['answer']}\n")
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
