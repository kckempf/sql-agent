"""Production-shape executor for LLM-emitted SQL.

Three defense layers under test here:
  1. read_only_uri — SQLite URI that refuses writes at the connection layer
  2. validate_sql — sqlglot allowlist: single SELECT/UNION, no DDL/DML
     anywhere in the tree (including nested in CTE writes)
  3. execute_safely — row cap + statement timeout on top of validation

The validation suite is the longest because that's where the threat
model lives: every rejected case is a class of attack the executor is
expected to refuse before SQLite/Postgres/etc. even sees it."""
from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from langchain_community.utilities import SQLDatabase
from sqlalchemy import create_engine, text

from sql_agent.safe_sql import (
    DEFAULT_MAX_ROWS,
    DEFAULT_TIMEOUT_S,
    SafeResult,
    SQLValidationError,
    execute_safely,
    read_only_uri,
    validate_sql,
)


# ---------- validate_sql: acceptances ---------------------------------------


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1",
        "SELECT * FROM observations",
        "SELECT c.name, o.value FROM countries c JOIN observations o ON c.id = o.country_id",
        # CTE prefix
        "WITH c AS (SELECT 1 AS x) SELECT * FROM c",
        # Set ops are read-only — allowed
        "SELECT 1 UNION SELECT 2",
        "SELECT 1 INTERSECT SELECT 2",
        "SELECT 1 EXCEPT SELECT 2",
        # Comments stripped during parse; benign
        "/* inline */ SELECT 1",
        "SELECT 1 -- ; DROP TABLE t",
    ],
)
def test_validate_accepts_read_only_queries(sql: str) -> None:
    """All canonical read-only forms pass without raising."""
    validate_sql(sql)  # must not raise


# ---------- validate_sql: rejections ----------------------------------------


@pytest.mark.parametrize(
    "sql,reason",
    [
        ("DROP TABLE observations", "drop"),
        ("INSERT INTO observations VALUES (1, 2, 3, 4, 5, 6)", "insert"),
        ("UPDATE observations SET value = 0", "update"),
        ("DELETE FROM observations", "delete"),
        ("CREATE TABLE t (x INTEGER)", "create"),
        ("ALTER TABLE observations ADD COLUMN x INTEGER", "alter"),
        ("ATTACH DATABASE 'evil.db' AS x", "attach"),
        ("PRAGMA writable_schema = 1", "pragma"),
    ],
)
def test_validate_rejects_top_level_ddl_dml(sql: str, reason: str) -> None:
    """No DDL/DML at the top level — these never reach the DB."""
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1; DROP TABLE t",
        "SELECT 1; SELECT 2",
        "DROP TABLE t; SELECT 1",
    ],
)
def test_validate_rejects_multi_statement(sql: str) -> None:
    """Semicolon-separated multi-statement is the classic injection vector
    on Postgres' simple query protocol. Reject categorically — the legitimate
    use case is zero."""
    with pytest.raises(SQLValidationError, match="multi-statement"):
        validate_sql(sql)


def test_validate_rejects_cte_write_smuggling() -> None:
    """Postgres allows writes inside CTEs: WITH x AS (DELETE ... RETURNING *)
    SELECT * FROM x parses with a Select at the top but mutates the table.
    The walk-based check catches it; a naive top-level check would not.
    This is the load-bearing case for the allowlist on non-SQLite backends."""
    smuggled = "WITH x AS (DELETE FROM observations RETURNING *) SELECT * FROM x"
    with pytest.raises(SQLValidationError):
        validate_sql(smuggled, dialect="postgres")


def test_validate_rejects_cte_insert_smuggling() -> None:
    """Same shape, INSERT instead of DELETE."""
    smuggled = (
        "WITH x AS (INSERT INTO observations VALUES (1,1,1,2020,1.0) RETURNING *) "
        "SELECT * FROM x"
    )
    with pytest.raises(SQLValidationError):
        validate_sql(smuggled, dialect="postgres")


@pytest.mark.parametrize(
    "sql",
    [
        "garbage",  # parses as a Column, not a Select — must reject
        "",  # empty after parse
        "   ",  # whitespace only
    ],
)
def test_validate_rejects_non_query(sql: str) -> None:
    """Anything that doesn't resolve to a top-level read query is out."""
    with pytest.raises(SQLValidationError):
        validate_sql(sql)


def test_validate_rejects_unparseable() -> None:
    """A genuine parse error surfaces as SQLValidationError, not a sqlglot
    exception — caller has one error class to catch."""
    with pytest.raises(SQLValidationError):
        validate_sql("SELECT FROM WHERE WHEN")


def test_validate_rejects_postgres_copy() -> None:
    """COPY ... FROM PROGRAM 'sh' is the Postgres RCE vector. Belongs in
    the forbidden set even though it's neither DDL nor DML."""
    with pytest.raises(SQLValidationError):
        validate_sql("COPY observations FROM PROGRAM 'evil.sh'", dialect="postgres")


# ---------- read_only_uri ---------------------------------------------------


def test_read_only_uri_refuses_writes(tmp_path: Path) -> None:
    """SQLite ?mode=ro raises 'attempt to write a readonly database' on any
    mutation. This is the layer that protects the file itself — defense in
    depth on top of validate_sql, but cheap and always-on."""
    db_path = tmp_path / "x.db"
    # Build a tiny DB in write mode
    conn = sqlite3.connect(db_path)
    conn.executescript("CREATE TABLE t (x INTEGER); INSERT INTO t VALUES (1);")
    conn.close()

    engine = create_engine(read_only_uri(db_path))
    with engine.connect() as ro_conn:
        # Reads work
        rows = list(ro_conn.exec_driver_sql("SELECT x FROM t"))
        assert rows == [(1,)]
        # Writes don't
        with pytest.raises(Exception, match=r"(?i)readonly"):
            ro_conn.exec_driver_sql("INSERT INTO t VALUES (2)")


def test_read_only_uri_format() -> None:
    """URI should use SQLite's file: scheme with mode=ro and uri=true.
    Regression guard against silent return to write mode."""
    uri = read_only_uri("/some/where/wdi.db")
    assert "mode=ro" in uri
    assert "uri=true" in uri.lower()


# ---------- execute_safely --------------------------------------------------


@pytest.fixture
def tiny_db(tmp_path: Path) -> SQLDatabase:
    """Five-row DB so we can test the row cap with small numbers."""
    db_path = tmp_path / "tiny.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        "CREATE TABLE t (x INTEGER); "
        "INSERT INTO t VALUES (1), (2), (3), (4), (5);"
    )
    conn.close()
    return SQLDatabase.from_uri(read_only_uri(db_path))


def test_execute_safely_returns_rows(tiny_db: SQLDatabase) -> None:
    """Happy path: validation passes, rows come back as tuples, truncated=False."""
    result = execute_safely(tiny_db, "SELECT x FROM t ORDER BY x")
    assert isinstance(result, SafeResult)
    assert result.rows == [(1,), (2,), (3,), (4,), (5,)]
    assert result.truncated is False


def test_execute_safely_caps_rows(tiny_db: SQLDatabase) -> None:
    """Asking for more rows than max_rows truncates and flags truncated=True.
    Important for production: a bad cartesian join can't OOM the answer
    node's prompt."""
    result = execute_safely(tiny_db, "SELECT x FROM t ORDER BY x", max_rows=3)
    assert result.rows == [(1,), (2,), (3,)]
    assert result.truncated is True


def test_execute_safely_marks_truncation_in_str(tiny_db: SQLDatabase) -> None:
    """str(result) is what the graph node stores in state['rows'] and what
    the answer node sees. Truncation must be visible there so the model
    doesn't confidently report a partial result as complete."""
    result = execute_safely(tiny_db, "SELECT x FROM t", max_rows=2)
    s = str(result)
    assert "truncated" in s.lower()


def test_execute_safely_raises_on_validation_failure(tiny_db: SQLDatabase) -> None:
    """Validation runs before any DB access — a rejected SQL never hits
    the executor."""
    with pytest.raises(SQLValidationError):
        execute_safely(tiny_db, "DROP TABLE t")


def test_execute_safely_interrupts_runaway_query(tiny_db: SQLDatabase) -> None:
    """A recursive CTE that has to materialize before returning is the
    canonical runaway. With a 0.2s timeout it should raise rather than
    spin forever. The exact exception depends on the driver — we just
    require that it raises within a bounded wall-clock window."""
    runaway = (
        "WITH RECURSIVE counter(n) AS ("
        "  SELECT 1 UNION ALL SELECT n + 1 FROM counter WHERE n < 100000000"
        ") "
        "SELECT count(*) FROM counter"
    )
    t0 = time.perf_counter()
    with pytest.raises(Exception):  # sqlite3.OperationalError after interrupt
        execute_safely(tiny_db, runaway, timeout_s=0.2)
    elapsed = time.perf_counter() - t0
    # Should fire well under 2s even with scheduling jitter
    assert elapsed < 2.0, f"timeout failed to fire; ran {elapsed:.2f}s"


def test_execute_safely_default_caps_match_constants(tiny_db: SQLDatabase) -> None:
    """Smoke test on the documented defaults — guards against a silent
    DEFAULT_MAX_ROWS = 1 typo making it through review."""
    assert DEFAULT_MAX_ROWS >= 100, "default cap should leave room for real queries"
    assert DEFAULT_TIMEOUT_S >= 5, "default timeout should leave room for real queries"
