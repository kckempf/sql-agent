from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import create_engine, inspect, text

from sql_agent.data import build_database


def test_build_database_creates_all_tables(built_db: Path) -> None:
    engine = create_engine(f"sqlite:///{built_db}")
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"regions", "income_groups", "countries", "indicators", "observations"} <= tables


def test_countries_are_unique_and_iso3(built_db: Path, seed_df: pd.DataFrame) -> None:
    engine = create_engine(f"sqlite:///{built_db}")
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT iso3, name FROM countries ORDER BY iso3")).fetchall()
    iso3s = [r[0] for r in rows]
    expected = sorted(set(seed_df["iso3"]))
    assert iso3s == expected


def test_observations_link_to_countries_and_indicators(built_db: Path, seed_df: pd.DataFrame) -> None:
    engine = create_engine(f"sqlite:///{built_db}")
    with engine.connect() as conn:
        n_obs = conn.execute(text("SELECT COUNT(*) FROM observations")).scalar()
        orphan_countries = conn.execute(
            text(
                "SELECT COUNT(*) FROM observations o "
                "LEFT JOIN countries c ON c.id = o.country_id "
                "WHERE c.id IS NULL"
            )
        ).scalar()
        orphan_indicators = conn.execute(
            text(
                "SELECT COUNT(*) FROM observations o "
                "LEFT JOIN indicators i ON i.id = o.indicator_id "
                "WHERE i.id IS NULL"
            )
        ).scalar()
    assert n_obs == len(seed_df)
    assert orphan_countries == 0
    assert orphan_indicators == 0


def test_countries_link_to_regions_and_income_groups(built_db: Path) -> None:
    engine = create_engine(f"sqlite:///{built_db}")
    with engine.connect() as conn:
        orphans = conn.execute(
            text(
                "SELECT COUNT(*) FROM countries c "
                "LEFT JOIN regions r ON r.id = c.region_id "
                "LEFT JOIN income_groups ig ON ig.id = c.income_group_id "
                "WHERE r.id IS NULL OR ig.id IS NULL"
            )
        ).scalar()
    assert orphans == 0


def test_build_database_is_idempotent(tmp_path: Path, seed_df: pd.DataFrame) -> None:
    db_path = tmp_path / "wdi.db"
    build_database(db_path, seed_long_df=seed_df)
    build_database(db_path, seed_long_df=seed_df)
    engine = create_engine(f"sqlite:///{db_path}")
    with engine.connect() as conn:
        n_countries = conn.execute(text("SELECT COUNT(*) FROM countries")).scalar()
        n_obs = conn.execute(text("SELECT COUNT(*) FROM observations")).scalar()
        n_indicators = conn.execute(text("SELECT COUNT(*) FROM indicators")).scalar()
    assert n_countries == seed_df["iso3"].nunique()
    assert n_indicators == seed_df["indicator_code"].nunique()
    assert n_obs == len(seed_df)


def test_observation_columns(built_db: Path) -> None:
    engine = create_engine(f"sqlite:///{built_db}")
    cols = {c["name"] for c in inspect(engine).get_columns("observations")}
    assert {"country_id", "indicator_id", "year", "value"} <= cols


def test_seed_df_missing_columns_raises(tmp_path: Path) -> None:
    bad = pd.DataFrame([{"iso3": "JPN", "country": "Japan"}])  # missing most columns
    with pytest.raises(ValueError, match="missing columns"):
        build_database(tmp_path / "x.db", seed_long_df=bad)
