"""End-to-end smoke test against a running yallmap on localhost:3001.

Skipped unless yallmap is reachable; an ANTHROPIC_API_KEY must also be set
because yallmap forwards the request to api.anthropic.com.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import requests
from langchain_community.utilities import SQLDatabase

from sql_agent.data import build_database
from sql_agent.graph import build_graph
from sql_agent.llm import build_llm
from sql_agent.safe_sql import read_only_uri


pytestmark = pytest.mark.smoke


def _yallmap_up() -> bool:
    try:
        r = requests.get("http://localhost:3001/health", timeout=1)
        return r.status_code == 200
    except requests.RequestException:
        return False


@pytest.mark.skipif(not _yallmap_up(), reason="yallmap not reachable at localhost:3001")
@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY not set")
def test_real_question_through_yallmap(tmp_path: Path) -> None:
    os.environ.setdefault("ANTHROPIC_BASE_URL", "http://localhost:3001")
    db_path = tmp_path / "wdi.db"
    build_database(db_path)
    db = SQLDatabase.from_uri(read_only_uri(db_path))

    llm, session_id = build_llm(session_id="sql-agent-smoke-test")
    graph = build_graph(llm=llm, db=db)
    final = graph.invoke({"question": "Which country had the highest life expectancy in 2020?"})

    assert final["answer"]
    assert isinstance(final["answer"], str)
    assert len(final["answer"]) > 10
    assert session_id == "sql-agent-smoke-test"
