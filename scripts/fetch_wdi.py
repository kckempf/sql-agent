#!/usr/bin/env python3
"""Fetch a curated slice of the World Bank World Development Indicators (WDI).

Writes a single long-format gzipped CSV at data/wdi_raw.csv.gz with columns:

    iso3, country, region, income_group, year,
    indicator_code, indicator_name, indicator_topic, indicator_unit, value

Re-running overwrites. The CSV is committed to the repo so the agent works
offline; this script only needs to run when you want to refresh.

Country/region/income_group metadata comes from /v2/country.
Observations come from /v2/country/all/indicator/{code} per indicator.
Aggregates (World, OECD, "Low income" as a country, etc.) are filtered out.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests


REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_CSV = REPO_ROOT / "data" / "wdi_raw.csv.gz"

API = "https://api.worldbank.org/v2"
YEAR_RANGE = "1960:2023"
PER_PAGE = 20_000
TIMEOUT = 60

# ~28 indicators across demographics, economy, education, health,
# infrastructure, environment, governance. Chosen for breadth + coverage.
INDICATORS: list[tuple[str, str]] = [
    # (code, topic — used to populate indicators.topic)
    ("SP.POP.TOTL",          "Demographics"),
    ("SP.DYN.LE00.IN",       "Demographics"),
    ("SP.DYN.TFRT.IN",       "Demographics"),
    ("SP.DYN.IMRT.IN",       "Health"),
    ("SH.DYN.MORT",          "Health"),
    ("SH.STA.MMRT",          "Health"),
    ("NY.GDP.PCAP.CD",       "Economy"),
    ("NY.GDP.MKTP.CD",       "Economy"),
    ("NY.GDP.MKTP.KD.ZG",    "Economy"),
    ("FP.CPI.TOTL.ZG",       "Economy"),
    ("SL.UEM.TOTL.ZS",       "Economy"),
    ("SI.POV.GINI",          "Economy"),
    ("SE.ADT.LITR.ZS",       "Education"),
    ("SE.XPD.TOTL.GD.ZS",    "Education"),
    ("SE.SEC.NENR",          "Education"),
    ("SH.XPD.CHEX.GD.ZS",    "Health"),
    ("SH.IMM.MEAS",          "Health"),
    ("SP.URB.TOTL.IN.ZS",    "Demographics"),
    ("SP.POP.65UP.TO.ZS",    "Demographics"),
    ("SP.POP.0014.TO.ZS",    "Demographics"),
    ("EG.ELC.ACCS.ZS",       "Infrastructure"),
    ("IT.NET.USER.ZS",       "Infrastructure"),
    ("IT.CEL.SETS.P2",       "Infrastructure"),
    ("EN.GHG.CO2.PC.CE.AR5", "Environment"),  # CO2 per capita (tonnes), AR5 method
    ("AG.LND.FRST.ZS",       "Environment"),
    ("EG.USE.ELEC.KH.PC",    "Infrastructure"),  # discontinued by WB; will skip if 404
    ("MS.MIL.XPND.GD.ZS",    "Governance"),
    ("BX.KLT.DINV.WD.GD.ZS", "Economy"),
]


def fetch_countries() -> pd.DataFrame:
    """Returns iso3 → (name, region, income_group), real countries only.

    The WB country endpoint returns aggregates (regions, income groups) as
    pseudo-countries with region.id == "NA". Drop those.
    """
    r = requests.get(
        f"{API}/country",
        params={"format": "json", "per_page": 400},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    payload = r.json()
    rows = payload[1]
    records = []
    for row in rows:
        if row["region"]["id"] == "NA":
            continue  # aggregate, not a real country
        records.append({
            "iso3": row["id"],
            "country": row["name"],
            "region": row["region"]["value"],
            "income_group": row["incomeLevel"]["value"],
        })
    df = pd.DataFrame.from_records(records)
    return df


def fetch_indicator(code: str) -> pd.DataFrame | None:
    """Returns iso3 / year / value / indicator metadata for one indicator code.

    Returns None if the WB API reports the indicator is unavailable (its
    payload is a single-element `[{"message": [...]}]` list instead of the
    usual `[meta, rows]` pair). Retries once on read-timeout.
    """
    last_err: Exception | None = None
    for attempt in (1, 2):
        try:
            r = requests.get(
                f"{API}/country/all/indicator/{code}",
                params={
                    "format": "json",
                    "date": YEAR_RANGE,
                    "per_page": PER_PAGE,
                },
                timeout=TIMEOUT,
            )
            r.raise_for_status()
            break
        except requests.exceptions.ReadTimeout as e:  # noqa: PERF203
            last_err = e
            if attempt == 2:
                raise
    payload = r.json()
    if not isinstance(payload, list) or len(payload) < 2:
        # WB returns [{"message": [...]}] for archived/deleted indicators.
        return None
    meta = payload[0]
    rows = payload[1] or []
    if meta.get("pages", 1) > 1:
        raise RuntimeError(f"{code}: paginated response not handled (got {meta['pages']} pages)")

    records = []
    indicator_name = None
    indicator_unit = None
    for row in rows:
        if row["value"] is None:
            continue
        indicator_name = row["indicator"]["value"]
        indicator_unit = row.get("unit") or None
        records.append({
            "iso3": row.get("countryiso3code") or "",
            "year": int(row["date"]),
            "indicator_code": code,
            "indicator_name": indicator_name,
            "indicator_unit": indicator_unit,
            "value": float(row["value"]),
        })
    return pd.DataFrame.from_records(records)


def main(indicators: Iterable[tuple[str, str]] = INDICATORS) -> int:
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    print(f"Fetching country metadata...", flush=True)
    countries = fetch_countries()
    print(f"  {len(countries)} countries", flush=True)

    frames: list[pd.DataFrame] = []
    code_to_topic = dict(indicators)
    for code, topic in indicators:
        print(f"Fetching {code}...", flush=True, end=" ")
        t0 = time.perf_counter()
        df = fetch_indicator(code)
        dt = time.perf_counter() - t0
        if df is None:
            print(f"   SKIP (archived/unavailable, {dt:5.1f}s)", flush=True)
            continue
        df["indicator_topic"] = topic
        print(f"{len(df):>7d} rows in {dt:5.1f}s", flush=True)
        frames.append(df)

    obs = pd.concat(frames, ignore_index=True)
    # Filter observations to known countries (drops aggregates that slip through
    # the indicator endpoint as iso3 codes like "WLD", "EUU", "OED").
    obs = obs.merge(countries, on="iso3", how="inner")

    cols = [
        "iso3", "country", "region", "income_group",
        "year", "indicator_code", "indicator_name",
        "indicator_topic", "indicator_unit", "value",
    ]
    out = obs[cols].sort_values(["iso3", "indicator_code", "year"]).reset_index(drop=True)
    out.to_csv(OUT_CSV, index=False, compression="gzip")

    print(f"\nwrote {OUT_CSV}")
    print(f"  rows:       {len(out):,}")
    print(f"  countries:  {out['iso3'].nunique()}")
    print(f"  indicators: {out['indicator_code'].nunique()}")
    print(f"  years:      {out['year'].min()}–{out['year'].max()}")
    size_mb = OUT_CSV.stat().st_size / 1_048_576
    print(f"  on disk:    {size_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
