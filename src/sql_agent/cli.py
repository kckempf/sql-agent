"""Interactive REPL — read a question, stream node outputs, print answer."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase

from .data import build_database
from .graph import build_graph
from .llm import build_llm
from .retrieval import IndicatorRetriever
from .safe_sql import read_only_uri


def _ensure_db() -> tuple[SQLDatabase, Path]:
    db_path = Path(os.getenv("SQL_AGENT_DB", "./data/wdi.db"))
    if not db_path.exists():
        print(f"[setup] Building {db_path} from data/wdi_raw.csv.gz…", file=sys.stderr)
        build_database(db_path)
    # Agent connection is read-only — defense in depth on top of the
    # safe_sql allowlist. Build scripts use a separate write connection.
    return SQLDatabase.from_uri(read_only_uri(db_path)), db_path


def _maybe_build_retriever(db_path: Path) -> IndicatorRetriever | None:
    """Build an IndicatorRetriever if SQL_AGENT_RETRIEVAL=1. Off by default so
    the REPL still runs with no Ollama dependency. When on, embeddings go to
    Ollama's /api/embed (yallmap doesn't proxy embeddings yet)."""
    if os.getenv("SQL_AGENT_RETRIEVAL", "0") not in ("1", "true", "True"):
        return None
    print("[setup] Building indicator retrieval index via Ollama…", file=sys.stderr)
    return IndicatorRetriever(db_path=db_path)


def main() -> int:
    load_dotenv()
    db, db_path = _ensure_db()
    retriever = _maybe_build_retriever(db_path)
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

            seen = 0
            final: dict | None = None
            for chunk in graph.stream({"question": question}, stream_mode="values"):
                final = chunk
                pad = chunk.get("scratchpad", [])
                while seen < len(pad):
                    print(pad[seen])
                    seen += 1

            if final and final.get("answer"):
                print(f"\n{final['answer']}\n")
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
