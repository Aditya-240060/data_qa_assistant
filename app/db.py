"""Read-only SQLite query execution helper."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, TypedDict

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "ecommerce.db"

_ALLOWED_READONLY_PRAGMAS = frozenset(
    {
        "table_info",
        "table_xinfo",
        "table_list",
        "index_list",
        "index_info",
        "database_list",
    }
)


class QueryResult(TypedDict):
    """Structured result returned by `run_readonly_query`."""

    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """Block database attach/detach and mutating pragmas."""
    if action in (sqlite3.SQLITE_ATTACH, sqlite3.SQLITE_DETACH):
        return sqlite3.SQLITE_DENY

    if action == sqlite3.SQLITE_PRAGMA:
        pragma_name = (arg1 or "").lower()
        if pragma_name in _ALLOWED_READONLY_PRAGMAS and arg2 is None:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    return sqlite3.SQLITE_OK


def run_readonly_query(
    sql: str,
    max_rows: int = 100,
    db_path: Path | str | None = None,
) -> QueryResult:
    """Execute a single SQL query in strict SQLite read-only mode.

    Opens the database using URI `mode=ro` and enforces `PRAGMA query_only = ON;`,
    caps returned rows at `max_rows`, and indicates truncation via `truncated`.
    """
    if not isinstance(sql, str) or not sql.strip():
        raise ValueError("SQL query must be a non-empty string.")
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")

    target_db = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    resolved_db = target_db.resolve()
    if not resolved_db.is_file():
        raise FileNotFoundError(f"SQLite database not found: {resolved_db}")

    ro_uri = f"{resolved_db.as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True)
    try:
        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(_readonly_authorizer)

        cursor = conn.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        fetched = cursor.fetchmany(max_rows + 1)
        truncated = len(fetched) > max_rows
        rows = [list(row) for row in fetched[:max_rows]]

        return {
            "columns": columns,
            "rows": rows,
            "truncated": truncated,
        }
    finally:
        conn.close()
