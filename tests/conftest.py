from pathlib import Path

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage

from sql_agent.data import build_database


class FakeToolCallingChatModel(FakeMessagesListChatModel):
    """Fake model that scripts AIMessage responses (including ones with
    tool_calls) and no-ops `bind_tools` so the graph's tool-binding works
    against it.

    The real graph calls `llm.bind_tools(tools)` inside `_query` and
    `_discover_schema`. The fake doesn't validate tool schemas — it just
    emits the next scripted AIMessage, which may itself contain tool_calls.
    Returning self from bind_tools is therefore a safe no-op."""

    def bind_tools(self, tools, **kwargs):  # noqa: ARG002 — intentionally ignored
        return self


def _query_tool_call(sql: str, call_id: str = "call_1") -> AIMessage:
    """Helper: an AIMessage whose only tool_call is sql_db_query(query=<sql>)."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "sql_db_query",
                "args": {"query": sql},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


# Long-format seed: 3 countries × 2 indicators × 2 years = 12 rows.
# Just enough to exercise every JOIN in the schema.
SEED_ROWS = [
    # Japan — high income, East Asia
    {"iso3": "JPN", "country": "Japan", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2000,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 81.1},
    {"iso3": "JPN", "country": "Japan", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2020,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 84.6},
    {"iso3": "JPN", "country": "Japan", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2000,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 38_532.0},
    {"iso3": "JPN", "country": "Japan", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2020,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 40_193.0},
    # Korea, Rep. — high income, East Asia
    {"iso3": "KOR", "country": "Korea, Rep.", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2000,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 76.0},
    {"iso3": "KOR", "country": "Korea, Rep.", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2020,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 83.4},
    {"iso3": "KOR", "country": "Korea, Rep.", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2000,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 12_257.0},
    {"iso3": "KOR", "country": "Korea, Rep.", "region": "East Asia & Pacific",
     "income_group": "High income", "year": 2020,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 31_721.0},
    # Norway — high income, Europe
    {"iso3": "NOR", "country": "Norway", "region": "Europe & Central Asia",
     "income_group": "High income", "year": 2000,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 78.6},
    {"iso3": "NOR", "country": "Norway", "region": "Europe & Central Asia",
     "income_group": "High income", "year": 2020,
     "indicator_code": "SP.DYN.LE00.IN", "indicator_name": "Life expectancy at birth, total (years)",
     "indicator_topic": "Demographics", "indicator_unit": None, "value": 83.3},
    {"iso3": "NOR", "country": "Norway", "region": "Europe & Central Asia",
     "income_group": "High income", "year": 2000,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 38_148.0},
    {"iso3": "NOR", "country": "Norway", "region": "Europe & Central Asia",
     "income_group": "High income", "year": 2020,
     "indicator_code": "NY.GDP.PCAP.CD", "indicator_name": "GDP per capita (current US$)",
     "indicator_topic": "Economy", "indicator_unit": None, "value": 67_390.0},
]


# SQL the FakeListChatModel "writes" for the happy-path test. Hits the new
# 5-table schema: countries × observations × indicators.
HAPPY_PATH_SQL = (
    "SELECT c.name, o.value "
    "FROM countries c "
    "JOIN observations o ON o.country_id = c.id "
    "JOIN indicators i  ON i.id = o.indicator_id "
    "WHERE i.code = 'SP.DYN.LE00.IN' AND o.year = 2020 "
    "ORDER BY o.value DESC LIMIT 1;"
)


@pytest.fixture
def seed_df() -> pd.DataFrame:
    return pd.DataFrame(SEED_ROWS)


@pytest.fixture
def built_db(tmp_path: Path, seed_df: pd.DataFrame) -> Path:
    db_path = tmp_path / "wdi.db"
    build_database(db_path, seed_long_df=seed_df)
    return db_path


# Minimal fake schema string passed to graph tests via `discovered_schema`.
# Skipping the real introspection lets FakeListChatModel keep emitting plain
# text — we still cover the think→query→answer topology and retry edges.
FAKE_DISCOVERED_SCHEMA = (
    "-- sql_db_list_tables()\n"
    "countries, income_groups, indicators, observations, regions\n\n"
    "-- sql_db_schema({'table_names': 'countries, indicators, observations'})\n"
    "CREATE TABLE countries (id INTEGER PRIMARY KEY, iso3 TEXT, name TEXT, "
    "region_id INTEGER, income_group_id INTEGER);\n"
    "CREATE TABLE indicators (id INTEGER PRIMARY KEY, code TEXT, name TEXT, topic TEXT);\n"
    "CREATE TABLE observations (id INTEGER PRIMARY KEY, country_id INTEGER, "
    "indicator_id INTEGER, year INTEGER, value REAL);"
)


class _StubRetriever:
    """A retriever that returns a fixed list — for graph tests that need a
    retriever-shaped object but don't want to depend on Ollama. Records
    calls so individual tests can assert on them. The default indicator list
    covers the codes the seed DB and graph topology tests reference."""

    DEFAULT = [
        {"code": "SP.DYN.LE00.IN", "name": "Life expectancy at birth (years)", "topic": "Demographics"},
        {"code": "NY.GDP.PCAP.CD", "name": "GDP per capita (current US$)", "topic": "Economy"},
        {"code": "SH.DYN.MORT", "name": "Under-5 mortality (per 1,000 live births)", "topic": "Health"},
    ]

    def __init__(self, indicators: list[dict] | None = None):
        self._indicators = list(indicators) if indicators is not None else list(self.DEFAULT)
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, question: str, k: int = 8) -> list[dict]:
        self.calls.append((question, k))
        return list(self._indicators)


@pytest.fixture
def fake_retriever() -> _StubRetriever:
    """The default retriever for graph tests — returns a small stable list
    of indicator codes covering what the seed DB and topology tests touch."""
    return _StubRetriever()


@pytest.fixture
def fake_llm_happy_path() -> FakeToolCallingChatModel:
    # Trace: think (plan text) → query (sql_db_query tool_call) → answer (text)
    return FakeToolCallingChatModel(
        responses=[
            AIMessage(content=(
                "Need to JOIN countries, observations, indicators on the life "
                "expectancy code SP.DYN.LE00.IN for year=2020, sort by value DESC."
            )),
            _query_tool_call(HAPPY_PATH_SQL),
            AIMessage(content="Japan had the highest life expectancy in 2020, at 84.6 years."),
        ]
    )


@pytest.fixture
def fake_llm_retry_then_succeed() -> FakeToolCallingChatModel:
    # Trace: think_1 → query_1 (bad SQL via tool_call) → execute fails →
    #        think_2 → query_2 (good SQL via tool_call) → answer
    return FakeToolCallingChatModel(
        responses=[
            AIMessage(content="Plan: query max life_expectancy for 2020 via JOIN on indicators."),
            _query_tool_call(
                "SELECT name, bogus_column FROM countries WHERE year = 2020;"
            ),
            AIMessage(content=(
                "Reconsider: bogus column does not exist; need to JOIN observations + indicators."
            )),
            _query_tool_call(HAPPY_PATH_SQL),
            AIMessage(content="Japan had the highest life expectancy in 2020."),
        ]
    )


# SQL that's valid + executes against the seed DB but returns zero rows —
# the seed has Japan / Korea / Norway, no USA. Models the "I picked the
# wrong indicator/filter" case the empty-rows retry is designed to catch.
EMPTY_RESULT_SQL = "SELECT name FROM countries WHERE iso3 = 'USA';"


# A read-only SELECT the model can issue as a probe — verifies the country
# exists and finds its iso3. Returns rows; should NOT be treated as the
# commit (the answer node never sees this).
PROBE_SQL = "SELECT name, iso3 FROM countries WHERE name LIKE '%Japan%';"


def _probe_tool_call(sql: str, call_id: str = "probe_1") -> AIMessage:
    """Helper: an AIMessage whose only tool_call is sql_db_probe(query=<sql>)."""
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "sql_db_probe",
                "args": {"query": sql},
                "id": call_id,
                "type": "tool_call",
            }
        ],
    )


@pytest.fixture
def fake_llm_probe_then_commit() -> FakeToolCallingChatModel:
    # Trace: think → query node turn 1 (probe to verify Japan exists) →
    #        query node turn 2 (commit analytical SQL) → answer.
    # The probe result returns as a ToolMessage; the model "uses" it on the
    # next turn (in this fake, it just emits the commit). Verifies the
    # multi-query loop: probes are bounded scratch, commits route to answer.
    return FakeToolCallingChatModel(
        responses=[
            AIMessage(content="Plan: verify Japan is in the DB, then query life expectancy."),
            _probe_tool_call(PROBE_SQL),
            _query_tool_call(HAPPY_PATH_SQL),
            AIMessage(content="Japan had the highest life expectancy in 2020."),
        ]
    )


@pytest.fixture
def fake_llm_empty_then_succeed() -> FakeToolCallingChatModel:
    # Trace: think_1 → query_1 (valid SQL, zero rows) → empty triggers retry →
    #        think_2 → query_2 (good SQL via tool_call) → answer.
    # Distinguishes from fake_llm_retry_then_succeed: the first query doesn't
    # error — it just returns []. That's the path the no-data-for-this-indicator
    # case hits in production.
    return FakeToolCallingChatModel(
        responses=[
            AIMessage(content="Plan: look up the USA in countries."),
            _query_tool_call(EMPTY_RESULT_SQL),
            AIMessage(content=(
                "Reconsider: USA not in this dataset slice; "
                "answer with life expectancy across what's there."
            )),
            _query_tool_call(HAPPY_PATH_SQL),
            AIMessage(content="Japan had the highest life expectancy in 2020."),
        ]
    )


@pytest.fixture
def fake_llm_always_fails() -> FakeToolCallingChatModel:
    # Trace: think_1 → query_1 (tool_call) → fails → think_2 → query_2 (tool_call) →
    #        fails (budget exhausted) → answer
    return FakeToolCallingChatModel(
        responses=[
            AIMessage(content="Plan attempt 1."),
            _query_tool_call("SELECT * FROM nonexistent_table;"),
            AIMessage(content="Plan attempt 2."),
            _query_tool_call("SELECT * FROM still_nonexistent;"),
            AIMessage(content=(
                "I was unable to answer this question — the schema does not "
                "contain the expected tables."
            )),
        ]
    )
