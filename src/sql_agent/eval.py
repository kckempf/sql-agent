"""Row normalization + comparison for the benchmark harness's Tier 2 metrics.

The benchmark captures the agent's final SQL per trial, re-executes it against
the same SQLite DB to get raw tuples (graph.AgentState stores rows as a
display string from SQLDatabase.run(); useful for the answer node, not for
comparison), then normalizes and compares against:

  - other trials of the same (model, question) → stability metric
  - the hand-graded reference set at tests/data/reference_answers.json → correctness

compare_mode is per-question:
  - 'exact' — order matters (top-N, ORDER BY-driven results)
  - 'set'   — order doesn't matter (GROUP BY averages, IN-clause lookups);
              rows are bagged so duplicates still differ

Floats compare within float_tol relative; everything else is exact-equal."""
from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from pathlib import Path


DEFAULT_FLOAT_TOL = 1e-3


def execute_sql(db_path: str | Path, sql: str) -> list[tuple]:
    """Run sql against the SQLite file and return the raw tuple rows.

    Uses sqlite3 directly rather than going back through SQLDatabase, so the
    return value is unambiguously tuples (SQLDatabase.run formats to a string).
    Raises sqlite3.Error on a bad query — caller decides whether to count that
    as a stability/correctness failure or surface it."""
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.execute(sql)
        return [tuple(row) for row in cur.fetchall()]
    finally:
        conn.close()


def _round_floats(row: tuple, tol: float) -> tuple:
    """Quantize floats to the comparison tolerance so .__eq__ and Counter() work.

    Counter keys must be hashable and equal-via-hash; floats that differ
    below tol need to land in the same bucket. We round to the nearest
    multiple of tol (3 decimals at tol=1e-3) — small enough that real
    differences survive, large enough that 0.1 vs 0.10000000001 don't split."""
    decimals = max(0, -int(round(math.log10(tol))))
    return tuple(round(v, decimals) if isinstance(v, float) else v for v in row)


def normalize_rows(
    rows: list[tuple],
    compare_mode: str,
    float_tol: float = DEFAULT_FLOAT_TOL,
) -> tuple:
    """Return a hashable signature for `rows` under `compare_mode`.

    'exact' preserves order; 'set' bags rows so order doesn't matter but
    duplicate-count does (one Monaco != two Monacos). Two row-lists with
    equal signatures compare equal under the chosen mode."""
    normalized = [_round_floats(r, float_tol) for r in rows]
    if compare_mode == "exact":
        return ("exact", tuple(normalized))
    if compare_mode == "set":
        # Counter is hashable-but-not-orderable; wrap its sorted items so the
        # signature itself is hashable.
        bag = Counter(normalized)
        return ("set", tuple(sorted(bag.items())))
    raise ValueError(f"unknown compare_mode: {compare_mode!r}")


def rows_equal(
    a: list[tuple],
    b: list[tuple],
    compare_mode: str,
    float_tol: float = DEFAULT_FLOAT_TOL,
) -> bool:
    return normalize_rows(a, compare_mode, float_tol) == normalize_rows(
        b, compare_mode, float_tol
    )


def matches_reference(
    rows: list[tuple],
    reference: dict,
    float_tol: float = DEFAULT_FLOAT_TOL,
) -> bool:
    """True if `rows` matches the reference's primary shape OR any shape
    listed under `accept_also`.

    The primary path is the canonical answer; `accept_also` exists for
    questions where the model can return a different-but-equivalent row
    shape (e.g. Q2: "how did X change between Y1 and Y2" — endpoint pairs
    vs a single delta vs wide endpoint+delta are all defensible). Each
    alternative may declare its own `compare_mode`; default is to inherit
    the parent's. Without `accept_also`, this is just `rows_equal` against
    the primary."""
    compare_mode = reference["compare_mode"]
    primary = [tuple(r) for r in reference["reference_rows"]]
    if rows_equal(rows, primary, compare_mode, float_tol):
        return True
    for alt in reference.get("accept_also", []):
        alt_rows = [tuple(r) for r in alt["rows"]]
        alt_mode = alt.get("compare_mode", compare_mode)
        if rows_equal(rows, alt_rows, alt_mode, float_tol):
            return True
    return False


def load_reference(path: str | Path) -> dict[int, dict]:
    """Read the reference JSON and key it by question id for O(1) lookup."""
    data = json.loads(Path(path).read_text())
    return {q["id"]: q for q in data["questions"]}
