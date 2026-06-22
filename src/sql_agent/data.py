"""World Development Indicators (WDI) → SQLite loader.

Builds a 5-table normalized schema (regions, income_groups, countries,
indicators, observations) and bulk-inserts.

Source of truth in real mode: bundled `data/wdi_raw.csv.gz` (curated subset
of the World Bank WDI — ~28 indicators × 217 countries × 1960–2023, long
format). Regenerate via `scripts/fetch_wdi.py`.

For tests, callers pass `seed_long_df` directly so we don't touch the disk."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy import create_engine, text


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CSV = REPO_ROOT / "data" / "wdi_raw.csv.gz"


# Columns expected in the long-format dataframe (either loaded from CSV or
# passed as seed_long_df by tests). Each row is one (country, indicator, year)
# observation, with country / region / income_group / indicator metadata
# denormalized inline.
LONG_COLUMNS = [
    "iso3", "country", "region", "income_group",
    "year", "indicator_code", "indicator_name",
    "indicator_topic", "indicator_unit", "value",
]


SCHEMA_SQL = """
DROP TABLE IF EXISTS observations;
DROP TABLE IF EXISTS countries;
DROP TABLE IF EXISTS indicators;
DROP TABLE IF EXISTS regions;
DROP TABLE IF EXISTS income_groups;

CREATE TABLE regions (
  id   INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);

CREATE TABLE income_groups (
  id   INTEGER PRIMARY KEY,
  name TEXT NOT NULL UNIQUE
);

CREATE TABLE countries (
  id              INTEGER PRIMARY KEY,
  iso3            TEXT    NOT NULL UNIQUE,
  name            TEXT    NOT NULL UNIQUE,
  region_id       INTEGER NOT NULL REFERENCES regions(id),
  income_group_id INTEGER NOT NULL REFERENCES income_groups(id)
);

CREATE TABLE indicators (
  id    INTEGER PRIMARY KEY,
  code  TEXT NOT NULL UNIQUE,
  name  TEXT NOT NULL,
  topic TEXT NOT NULL,
  unit  TEXT
);

CREATE TABLE observations (
  id           INTEGER PRIMARY KEY,
  country_id   INTEGER NOT NULL REFERENCES countries(id),
  indicator_id INTEGER NOT NULL REFERENCES indicators(id),
  year         INTEGER NOT NULL,
  value        REAL    NOT NULL,
  UNIQUE (country_id, indicator_id, year)
);

CREATE INDEX idx_obs_year         ON observations(year);
CREATE INDEX idx_obs_country      ON observations(country_id);
CREATE INDEX idx_obs_indicator    ON observations(indicator_id);
CREATE INDEX idx_countries_region ON countries(region_id);
CREATE INDEX idx_countries_income ON countries(income_group_id);
"""


def _load_long_df(csv_path: Path = DEFAULT_CSV) -> pd.DataFrame:
    return pd.read_csv(csv_path)


def _enum_table(values: pd.Series) -> pd.DataFrame:
    """Build a 1-indexed id/name DataFrame from a deduped series of names."""
    df = pd.DataFrame({"name": sorted(values.dropna().unique())})
    df.index += 1
    return df.rename_axis("id").reset_index()


def build_database(
    db_path: str | Path,
    seed_long_df: Optional[pd.DataFrame] = None,
) -> Path:
    """Build (or rebuild) the WDI SQLite DB at db_path.

    Idempotent: drops and recreates all tables. If seed_long_df is provided,
    uses it instead of reading the bundled CSV."""
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    df = seed_long_df.copy() if seed_long_df is not None else _load_long_df()
    missing = set(LONG_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"seed_long_df missing columns: {missing}")

    engine = create_engine(f"sqlite:///{db_path}")
    with engine.begin() as conn:
        for stmt in [s.strip() for s in SCHEMA_SQL.split(";") if s.strip()]:
            conn.execute(text(stmt))

        regions = _enum_table(df["region"])
        regions.to_sql("regions", conn, if_exists="append", index=False)

        incomes = _enum_table(df["income_group"])
        incomes.to_sql("income_groups", conn, if_exists="append", index=False)

        countries = (
            df[["iso3", "country", "region", "income_group"]]
            .drop_duplicates()
            .sort_values("iso3")
            .reset_index(drop=True)
        )
        region_id = dict(zip(regions["name"], regions["id"]))
        income_id = dict(zip(incomes["name"], incomes["id"]))
        countries_out = pd.DataFrame({
            "iso3": countries["iso3"],
            "name": countries["country"],
            "region_id": countries["region"].map(region_id),
            "income_group_id": countries["income_group"].map(income_id),
        })
        countries_out.index += 1
        countries_out = countries_out.rename_axis("id").reset_index()
        countries_out.to_sql("countries", conn, if_exists="append", index=False)

        indicators = (
            df[["indicator_code", "indicator_name", "indicator_topic", "indicator_unit"]]
            .drop_duplicates(subset=["indicator_code"])
            .sort_values("indicator_code")
            .reset_index(drop=True)
        )
        indicators_out = pd.DataFrame({
            "code": indicators["indicator_code"],
            "name": indicators["indicator_name"],
            "topic": indicators["indicator_topic"],
            "unit": indicators["indicator_unit"],
        })
        indicators_out.index += 1
        indicators_out = indicators_out.rename_axis("id").reset_index()
        indicators_out.to_sql("indicators", conn, if_exists="append", index=False)

        iso_to_id = dict(zip(countries_out["iso3"], countries_out["id"]))
        ind_to_id = dict(zip(indicators_out["code"], indicators_out["id"]))
        obs = pd.DataFrame({
            "country_id": df["iso3"].map(iso_to_id),
            "indicator_id": df["indicator_code"].map(ind_to_id),
            "year": df["year"].astype(int),
            "value": df["value"].astype(float),
        }).dropna(subset=["country_id", "indicator_id", "value"])
        obs["country_id"] = obs["country_id"].astype(int)
        obs["indicator_id"] = obs["indicator_id"].astype(int)
        obs.to_sql("observations", conn, if_exists="append", index=False)

    return db_path
