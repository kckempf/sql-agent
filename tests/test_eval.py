"""Pure tests for sql_agent.eval — row normalization, comparison modes, and
the float-tolerance bucketing. No DB, no LLM."""
from __future__ import annotations

import json

import pytest

from sql_agent.eval import (
    DEFAULT_FLOAT_TOL,
    execute_sql,
    load_reference,
    matches_reference,
    normalize_rows,
    rows_equal,
)


def test_exact_mode_is_order_sensitive() -> None:
    a = [("X", 1), ("Y", 2)]
    b = [("Y", 2), ("X", 1)]
    assert rows_equal(a, a, "exact")
    assert not rows_equal(a, b, "exact")


def test_set_mode_ignores_order() -> None:
    a = [("X", 1), ("Y", 2)]
    b = [("Y", 2), ("X", 1)]
    assert rows_equal(a, b, "set")


def test_set_mode_respects_multiplicity() -> None:
    """Set mode bags rows — one Monaco != two Monacos. Useful when an agent
    accidentally double-joins and inflates results."""
    a = [("Monaco", 86.0)]
    b = [("Monaco", 86.0), ("Monaco", 86.0)]
    assert not rows_equal(a, b, "set")


def test_float_tolerance_buckets_near_equal_values() -> None:
    """86.089 vs 86.0894 differ below tol=1e-3 → equal. 86.089 vs 86.10 don't."""
    a = [("Monaco", 86.089)]
    b = [("Monaco", 86.0894)]
    c = [("Monaco", 86.10)]
    assert rows_equal(a, b, "exact")
    assert not rows_equal(a, c, "exact")


def test_float_tolerance_overridable() -> None:
    a = [("X", 1.0)]
    b = [("X", 1.4)]
    # Default tol=1e-3 — these differ
    assert not rows_equal(a, b, "exact")
    # With a coarser tol the rounding folds them together
    assert rows_equal(a, b, "exact", float_tol=1.0)


def test_mixed_int_and_float_columns_normalize() -> None:
    """Q2-style: year (int) + value (float). Ints survive untouched; floats
    get rounded to the tol bucket."""
    a = [(2000, 9.80411), (2020, 8.39712)]
    b = [(2000, 9.8041), (2020, 8.3971)]
    assert rows_equal(a, b, "set")


def test_normalize_returns_hashable_signature() -> None:
    """Both modes must produce a hashable signature so the benchmark can
    bucket trials by 'identical row outcome' using a dict/Counter."""
    rows = [("X", 1.0), ("Y", 2.0)]
    sig_exact = normalize_rows(rows, "exact")
    sig_set = normalize_rows(rows, "set")
    {sig_exact: 1, sig_set: 1}  # would raise TypeError if unhashable


def test_unknown_compare_mode_raises() -> None:
    with pytest.raises(ValueError, match="unknown compare_mode"):
        normalize_rows([], "nope")


def test_load_reference_keys_by_id(tmp_path) -> None:
    payload = {
        "float_tol": 1e-3,
        "questions": [
            {"id": 1, "question": "q1", "reference_rows": [["X"]], "compare_mode": "exact"},
            {"id": 2, "question": "q2", "reference_rows": [["Y"]], "compare_mode": "set"},
        ],
    }
    p = tmp_path / "ref.json"
    p.write_text(json.dumps(payload))
    ref = load_reference(p)
    assert set(ref) == {1, 2}
    assert ref[1]["compare_mode"] == "exact"
    assert ref[2]["question"] == "q2"


def test_execute_sql_returns_tuples(tmp_path) -> None:
    """Smoke check that execute_sql returns raw tuples, not strings — that's
    the whole reason it bypasses SQLDatabase.run()."""
    import sqlite3
    db = tmp_path / "t.db"
    conn = sqlite3.connect(str(db))
    conn.execute("CREATE TABLE t (name TEXT, v REAL)")
    conn.executemany("INSERT INTO t VALUES (?, ?)", [("X", 1.0), ("Y", 2.5)])
    conn.commit()
    conn.close()

    rows = execute_sql(db, "SELECT name, v FROM t ORDER BY name")
    assert rows == [("X", 1.0), ("Y", 2.5)]
    assert all(isinstance(r, tuple) for r in rows)


def test_matches_reference_matches_primary() -> None:
    """No accept_also configured → behaves identically to rows_equal against
    the primary reference rows."""
    reference = {
        "reference_rows": [[2000, 9.8041], [2020, 8.3971]],
        "compare_mode": "set",
    }
    assert matches_reference([(2000, 9.8041), (2020, 8.3971)], reference)
    assert not matches_reference([(2000, 9.8041)], reference)


def test_matches_reference_accepts_alternative_shape() -> None:
    """A model that returned a delta-only row instead of two endpoint rows
    should grade correct when the reference lists that shape under
    accept_also. This is the Q2 case."""
    reference = {
        "reference_rows": [[2000, 9.8041], [2020, 8.3971]],
        "compare_mode": "set",
        "accept_also": [
            {"rows": [[-1.407]], "rationale": "delta-only"},
            {"rows": [[9.8041, 8.3971, -1.407]], "rationale": "wide endpoints+delta"},
        ],
    }
    # Primary shape still matches
    assert matches_reference([(2000, 9.8041), (2020, 8.3971)], reference)
    # Delta-only alternative
    assert matches_reference([(-1.407,)], reference)
    # Wide alternative
    assert matches_reference([(9.8041, 8.3971, -1.407)], reference)
    # A wrong answer still fails
    assert not matches_reference([(2000, 7.0), (2020, 8.0)], reference)


def test_matches_reference_alternative_can_override_compare_mode() -> None:
    """An accept_also shape may declare its own compare_mode if the structure
    differs from the primary's. Defaults to inheriting the parent mode."""
    reference = {
        "reference_rows": [["A", 1], ["B", 2]],
        "compare_mode": "exact",
        "accept_also": [
            {"rows": [["B", 2], ["A", 1]], "compare_mode": "set"},
        ],
    }
    # Primary mode is exact — a reordered match fails the primary
    assert not rows_equal([("B", 2), ("A", 1)], [("A", 1), ("B", 2)], "exact")
    # But the alternative declares 'set' so reordered rows match it
    assert matches_reference([("B", 2), ("A", 1)], reference)


def test_real_reference_set_loads_and_normalizes() -> None:
    """The bundled reference_answers.json should parse cleanly and every
    entry should produce a stable signature — guards against drift in the
    JSON shape or compare_mode typos when the file is hand-edited."""
    from pathlib import Path
    ref_path = Path(__file__).parent / "data" / "reference_answers.json"
    ref = load_reference(ref_path)
    assert set(ref) == {1, 2, 3, 4, 5}
    for qid, entry in ref.items():
        rows = [tuple(r) for r in entry["reference_rows"]]
        sig = normalize_rows(rows, entry["compare_mode"])
        assert sig is not None
