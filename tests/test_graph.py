from pathlib import Path

from langchain_community.utilities import SQLDatabase
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from sql_agent.graph import build_graph
from tests.conftest import FAKE_DISCOVERED_SCHEMA


def _db(built_db: Path) -> SQLDatabase:
    return SQLDatabase.from_uri(f"sqlite:///{built_db}")


def _invoke(graph, question: str) -> dict:
    """Topology-test helper: pre-seed `discovered_schema` so the think node
    skips its tool-call loop and we can keep using FakeListChatModel."""
    return graph.invoke({"question": question, "discovered_schema": FAKE_DISCOVERED_SCHEMA})


def test_happy_path_produces_answer(built_db: Path, fake_llm_happy_path: FakeListChatModel) -> None:
    graph = build_graph(llm=fake_llm_happy_path, db=_db(built_db))
    final = _invoke(graph, "Which country had the highest life expectancy in 2020?")

    assert final["answer"]
    assert "Japan" in final["answer"]
    assert final["scratchpad"]
    assert any("think" in line.lower() for line in final["scratchpad"])
    assert final["error"] is None
    assert final["retries"] == 0


def test_retry_path_recovers_after_bad_sql(built_db: Path, fake_llm_retry_then_succeed: FakeListChatModel) -> None:
    graph = build_graph(llm=fake_llm_retry_then_succeed, db=_db(built_db))
    final = _invoke(graph, "Which country had the highest life expectancy in 2020?")

    assert final["answer"]
    assert "Japan" in final["answer"]
    assert final["retries"] == 1
    # The first attempt's error should be visible in scratchpad
    assert any("error" in line.lower() or "bogus" in line.lower() for line in final["scratchpad"])


def test_retry_budget_terminates(built_db: Path, fake_llm_always_fails: FakeListChatModel) -> None:
    graph = build_graph(llm=fake_llm_always_fails, db=_db(built_db))
    final = _invoke(graph, "Which country had the highest life expectancy in 2020?")

    assert final["retries"] == 2
    assert final["answer"]
    assert final["error"] is not None
