from pathlib import Path

import pandas as pd
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from sql_agent.data import build_database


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


@pytest.fixture
def fake_llm_happy_path() -> FakeListChatModel:
    return FakeListChatModel(
        responses=[
            "Need to JOIN countries, observations, indicators on the life "
            "expectancy code SP.DYN.LE00.IN for year=2020, sort by value DESC.",
            HAPPY_PATH_SQL,
            "Japan had the highest life expectancy in 2020, at 84.6 years.",
        ]
    )


@pytest.fixture
def fake_llm_retry_then_succeed() -> FakeListChatModel:
    return FakeListChatModel(
        responses=[
            "Plan: query max life_expectancy for 2020 via JOIN on indicators.",
            "SELECT name, bogus_column FROM countries WHERE year = 2020;",
            "Reconsider: bogus column does not exist; need to JOIN observations + indicators.",
            HAPPY_PATH_SQL,
            "Japan had the highest life expectancy in 2020.",
        ]
    )


@pytest.fixture
def fake_llm_always_fails() -> FakeListChatModel:
    # Trace: think_1 → query_1 (fail, retries=1) → think_2 →
    #        query_2 (fail, retries=2 — budget exhausted) → answer
    return FakeListChatModel(
        responses=[
            "Plan attempt 1.",
            "SELECT * FROM nonexistent_table;",
            "Plan attempt 2.",
            "SELECT * FROM still_nonexistent;",
            "I was unable to answer this question — the schema does not contain the expected tables.",
        ]
    )
