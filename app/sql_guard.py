"""SQLite query validation and sanitization using sqlglot."""

from __future__ import annotations

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

_DISALLOWED_AST_NODES: tuple[type[exp.Expression], ...] = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Pragma,
    exp.Attach,
    exp.Detach,
    exp.Merge,
    exp.TruncateTable,
    exp.LoadData,
    exp.Set,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Into,
    exp.Kill,
    exp.Use,
    exp.Analyze,
)


class UnsafeSQLError(ValueError):
    """Raised when a SQL query is empty, malformed, multi-statement, or unsafe."""


def _parse_single_statement(sql: str) -> exp.Expression:
    """Parse raw SQL in SQLite dialect and enforce a single non-empty statement."""
    if not isinstance(sql, str) or not sql.strip():
        raise UnsafeSQLError("SQL query cannot be empty.")

    try:
        parsed = sqlglot.parse(sql, read="sqlite")
    except sqlglot_errors.ParseError as exc:
        raise UnsafeSQLError(f"Invalid SQLite syntax: {exc}") from exc

    statements = [
        node
        for node in parsed
        if node is not None and not isinstance(node, exp.Semicolon)
    ]
    if not statements:
        raise UnsafeSQLError("SQL query cannot be empty.")
    if len(statements) > 1:
        raise UnsafeSQLError("Multiple SQL statements are not allowed.")

    return statements[0]


def _enforce_limit(stmt: exp.Query, max_rows: int) -> exp.Query:
    """Ensure the top-level query has a numeric LIMIT no greater than max_rows."""
    limit_node = stmt.args.get("limit")
    if limit_node is None:
        return stmt.limit(max_rows)

    limit_expr = limit_node.expression
    limit_value: int | None = None
    if isinstance(limit_expr, exp.Literal) and not limit_expr.is_string:
        raw_val = str(limit_expr.this)
        if raw_val.isdigit():
            limit_value = int(raw_val)

    if limit_value is None or limit_value > max_rows:
        return stmt.limit(max_rows)

    return stmt


def sanitize_sql(sql: str, max_rows: int = 100) -> str:
    """Validate SQLite SQL as a single read-only SELECT/CTE and cap LIMIT.

    Args:
        sql: Candidate SQL query string.
        max_rows: Maximum allowed row limit (must be a positive integer).

    Returns:
        Sanitized SQLite SQL string with LIMIT <= max_rows.

    Raises:
        UnsafeSQLError: If the query is empty, unparseable, multi-statement,
            non-SELECT, or contains any mutating/administrative SQL construct.
        ValueError: If max_rows is not a positive integer.
    """
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")

    stmt = _parse_single_statement(sql)

    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        raise UnsafeSQLError(
            f"Only read-only SELECT queries are allowed; got {type(stmt).__name__}."
        )

    for node in stmt.walk():
        if isinstance(node, _DISALLOWED_AST_NODES):
            raise UnsafeSQLError(
                f"Disallowed SQL operation detected: {type(node).__name__}."
            )

    bounded_stmt = _enforce_limit(stmt, max_rows)
    return bounded_stmt.sql(dialect="sqlite")
