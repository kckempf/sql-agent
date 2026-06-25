"""Production-shape executor for SQL the agent emits.

The graph's query node calls execute_safely() instead of SQLDatabase.run()
directly. That gives three guarantees:

1. **Read-only at the connection layer** (read_only_uri). SQLite's
   ?mode=ro refuses any mutation; the equivalent on Postgres / MySQL /
   warehouses is a SELECT-only role or session flag — all primary defenses
   in their own world.

2. **Statement allowlist via sqlglot** (validate_sql). Single read-only
   query (SELECT / UNION / INTERSECT / EXCEPT), CTE prefix allowed. Rejects
   multi-statement smuggling, top-level DDL/DML, and DDL/DML *nested* in
   CTE writes — the Postgres `WITH x AS (DELETE … RETURNING *) SELECT * FROM x`
   trick that a top-level type check misses.

3. **Row cap + statement timeout** (execute_safely). Bounds resource use
   on legitimate-but-expensive queries — a cartesian join can't OOM the
   answer node's prompt, and a recursive CTE can't spin forever.

For SQLite specifically, layer 1 already blocks layer 2's main concerns,
so the allowlist is defense-in-depth. We do it anyway: a production
deployment would not be on SQLite, and adding the parser layer under
fire later is harder than carrying it from day one."""
from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import expressions as exp
from langchain_community.utilities import SQLDatabase


# Resource caps. Tuned for "real questions over a normalized analytics
# schema" — a country/year GROUP BY rarely exceeds a few hundred rows;
# 1000 leaves headroom without letting a cartesian join through.
DEFAULT_MAX_ROWS = 1000
DEFAULT_TIMEOUT_S = 30.0

# Per-cell character cap. A legitimate analytics datum — a country name,
# an indicator code, a numeric value — fits comfortably below 500 chars.
# Anything bigger is either bad data or a smuggled prompt; either way we
# truncate before it reaches the answer node.
DEFAULT_MAX_CELL_CHARS = 500

# Control + invisible characters that have no legitimate place in tabular
# data and are real prompt-injection vectors:
#   - C0/C1 control (NUL through US, DEL) except TAB / LF / CR which are
#     legal in textual columns
#   - Unicode bidi overrides (U+202A-U+202E, U+2066-U+2069) — can flip
#     text rendering and hide instructions in the visible output
#   - Zero-width chars (ZWSP, ZWNJ, ZWJ) — invisible payload
#   - Left-to-right / right-to-left marks (U+200E, U+200F)
#   - BOM (U+FEFF)
_CONTROL_CHARS_RE = re.compile(
    "["
    "\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f\\x7f"    # C0 controls except TAB/LF/CR
    "\\u200b-\\u200f"                          # ZWSP/ZWNJ/ZWJ + LRM/RLM
    "\\u202a-\\u202e"                          # bidi overrides
    "\\u2066-\\u2069"                          # bidi isolates
    "\\ufeff"                                  # BOM
    "]"
)


class SQLValidationError(Exception):
    """Raised by validate_sql when a query fails the allowlist. The graph's
    retry loop catches this distinctly from execution errors so the model
    gets feedback that says 'this isn't a valid query type' rather than
    'this query had a SQL error'."""


# Top-level expression types that mean "read-only query." Everything else
# at the top level is rejected outright.
_ALLOWED_TOP_LEVEL: tuple[type, ...] = (
    exp.Select,
    exp.Union,
    exp.Intersect,
    exp.Except,
)

# Forbidden expression types — walked across the whole tree (catches
# DDL/DML nested in CTE writes, subqueries, etc.).
_FORBIDDEN_ANYWHERE: tuple[type, ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Attach,  # SQLite ATTACH DATABASE
    exp.Pragma,  # SQLite PRAGMA
    exp.Use,  # warehouse USE DATABASE
    exp.Set,  # SET search_path = ... — session config mutation
    exp.Transaction,  # BEGIN
    exp.Commit,
    exp.Rollback,
    exp.Copy,  # Postgres COPY ... FROM PROGRAM — RCE vector
)


def sanitize_cell(value: Any, max_chars: int = DEFAULT_MAX_CELL_CHARS) -> Any:
    """Strip prompt-injection control chars from string cells and cap length.

    Non-string values (ints, floats, None, bytes) pass through unchanged.
    The cap exists because a legitimate analytics value is short — a country
    name, an indicator code, a numeric — so anything larger is either bad
    data or a smuggled prompt. Truncation appends an explicit marker so
    the answer node sees that something was cut, rather than silently
    receiving a partial value.

    This is one of two prompt-injection defenses on the data path; the
    other is the <query_result> delimiter discipline in _answer. Together
    they make casual injection harder and the threat model legible, but
    they don't categorically prevent a hostile data source from misleading
    the model."""
    if not isinstance(value, str):
        return value
    cleaned = _CONTROL_CHARS_RE.sub("", value)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + f"…[cell truncated; was {len(cleaned)} chars]"
    return cleaned


def read_only_uri(db_path: str | Path) -> str:
    """SQLite URI that opens the file read-only via SQLite's URI filename
    syntax. The agent's connection should always use this; only build
    scripts (build_db.py, data.py) get write access.

    Tested in test_safe_sql.py — any INSERT/UPDATE/DELETE on the resulting
    connection raises 'attempt to write a readonly database'."""
    return f"sqlite:///file:{db_path}?mode=ro&uri=true"


def validate_sql(sql: str, dialect: str = "sqlite") -> None:
    """Parse and allowlist the SQL. Raises SQLValidationError on rejection.

    Acceptance rule: exactly one statement, top level in _ALLOWED_TOP_LEVEL,
    with no _FORBIDDEN_ANYWHERE node in the entire parse tree. The walk
    catches CTE-write smuggling (`WITH x AS (DELETE ... RETURNING *) SELECT
    * FROM x`) that a naive top-level check would miss."""
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise SQLValidationError(f"unparseable SQL: {exc}") from exc

    if not statements:
        raise SQLValidationError("empty SQL")
    if len(statements) > 1:
        raise SQLValidationError(
            f"multi-statement SQL not allowed (got {len(statements)} statements)"
        )

    stmt = statements[0]
    if not isinstance(stmt, _ALLOWED_TOP_LEVEL):
        raise SQLValidationError(
            f"only SELECT/UNION/INTERSECT/EXCEPT allowed at top level; "
            f"got {type(stmt).__name__}"
        )

    for node in stmt.walk():
        if isinstance(node, _FORBIDDEN_ANYWHERE):
            raise SQLValidationError(
                f"forbidden expression in query: {type(node).__name__}"
            )


@dataclass
class SafeResult:
    """Execution result with explicit truncation signal. str() includes
    a [truncated] marker when rows were capped — the answer node sees
    this and should hedge accordingly."""

    rows: list[tuple]
    truncated: bool

    def __str__(self) -> str:
        body = repr(self.rows)
        if self.truncated:
            return f"{body}\n[truncated to {len(self.rows)} rows; result was longer]"
        return body


def execute_safely(
    db: SQLDatabase,
    sql: str,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    dialect: str = "sqlite",
) -> SafeResult:
    """Validate, execute under a row cap and timeout, return a SafeResult.

    The SQL is parsed and allowlisted before we touch the DB at all —
    a rejected query never sees the engine. Execution opens a SQLAlchemy
    connection, arms a Timer that calls sqlite3.Connection.interrupt()
    on the driver connection after timeout_s, fetches up to max_rows+1
    rows, and reports truncation if we got the extra one.

    Raises SQLValidationError if the allowlist rejects the SQL. Any other
    exception (driver OperationalError from the timeout interrupt, SQL
    runtime error, etc.) propagates — the graph node turns those into
    state['error'] for the retry loop."""
    validate_sql(sql, dialect=dialect)

    # Use SQLDatabase's underlying engine; ._engine is private but it's the
    # only handle SQLDatabase exposes. Acceptable trade — langchain
    # internals use it too.
    engine = db._engine
    with engine.connect() as conn:
        timer = _arm_timeout(conn, timeout_s)
        try:
            result = conn.exec_driver_sql(sql)
            # fetchmany(max+1) so we can detect truncation by seeing one
            # extra row. Beats fetchall() + slice for memory.
            raw = result.fetchmany(max_rows + 1)
        finally:
            timer.cancel()

    truncated = len(raw) > max_rows
    # Sanitize every cell at the boundary so every downstream consumer
    # (answer node prompt, scratchpad, benchmark transcript) sees the
    # cleaned form.
    rows = [tuple(sanitize_cell(c) for c in r) for r in raw[:max_rows]]
    return SafeResult(rows=rows, truncated=truncated)


def _arm_timeout(conn: Any, timeout_s: float) -> threading.Timer:
    """Fire conn.driver_connection.interrupt() after timeout_s. SQLite's
    interrupt() is thread-safe and signals the VM to abort at the next
    instruction boundary — the in-flight execute() raises
    OperationalError('interrupted').

    Other drivers expose analogs (psycopg's cancel(), MySQLdb's kill_query),
    but the method name differs; if interrupt isn't available we silently
    no-op rather than fail the query. This is the spot to add dispatch
    when a non-SQLite backend lands."""
    raw_conn = conn.connection.driver_connection

    def fire() -> None:
        try:
            raw_conn.interrupt()
        except (AttributeError, Exception):
            # No interrupt on this driver, or already closed; nothing
            # useful to do from a Timer thread.
            pass

    timer = threading.Timer(timeout_s, fire)
    timer.daemon = True
    timer.start()
    return timer
