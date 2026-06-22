#!/usr/bin/env python3
"""One-shot: build the WDI SQLite DB at ./data/wdi.db (idempotent)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Allow running this file directly without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from sql_agent.data import build_database


def main() -> int:
    load_dotenv()
    db_path = Path(os.getenv("SQL_AGENT_DB", "./data/wdi.db"))
    out = build_database(db_path)
    print(f"built {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
