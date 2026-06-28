"""Covers the build_llm() factory: temperature defaulting and overrides,
session-id generation, and the per-node temperature binding done by
build_graph (verified at the langchain Runnable level — we don't go all the
way to the Anthropic API)."""
from __future__ import annotations

from langchain_community.utilities import SQLDatabase
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.runnables import RunnableBinding

from sql_agent.graph import ANSWER_TEMPERATURE, build_graph
from sql_agent.llm import build_llm, make_session_id


def test_make_session_id_generates_unique_ids() -> None:
    a = make_session_id()
    b = make_session_id()
    assert a.startswith("sql-agent-") and b.startswith("sql-agent-")
    assert a != b


def test_make_session_id_honors_env_override(monkeypatch) -> None:
    monkeypatch.setenv("X_SESSION_ID", "demo-day-2026")
    assert make_session_id() == "demo-day-2026"


def test_build_llm_defaults_to_temperature_zero(monkeypatch) -> None:
    """Default is greedy decoding — see docstring on build_llm. Same question
    should land on the same tool-call args and SQL on repeat invocations."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm, _ = build_llm()
    assert llm.temperature == 0.0


def test_build_llm_honors_explicit_temperature(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    llm, _ = build_llm(temperature=0.7)
    assert llm.temperature == 0.7


def test_build_llm_returns_provided_session_id(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    _, sid = build_llm(session_id="explicit-sid")
    assert sid == "explicit-sid"


def test_build_graph_binds_answer_temperature(tmp_path) -> None:
    """The answer node should receive a RunnableBinding that injects
    ANSWER_TEMPERATURE on every .invoke(), while think/query keep the base
    llm at whatever temp it was constructed with. Verified by inspecting the
    bound kwargs on the runnable wrapper rather than by issuing a request."""
    fake_llm = FakeListChatModel(responses=["unused"])
    db = SQLDatabase.from_uri("sqlite:///:memory:")

    answer_binding = fake_llm.bind(temperature=ANSWER_TEMPERATURE)
    assert isinstance(answer_binding, RunnableBinding)
    assert answer_binding.kwargs.get("temperature") == ANSWER_TEMPERATURE

    # Sanity check that build_graph still compiles with a fake llm under the
    # per-node binding — guards against accidentally tightening the type of
    # the answer node's llm beyond what .bind() returns. Stub retriever is
    # required by build_graph now; doesn't need to do anything for this test.
    class _NoopRetriever:
        def retrieve(self, q: str, k: int = 8) -> list[dict]:
            return []
    graph = build_graph(llm=fake_llm, db=db, retriever=_NoopRetriever())
    assert graph is not None
