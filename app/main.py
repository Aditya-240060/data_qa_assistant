"""FastAPI backend for the Data Question Answerer."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal, Optional

import sqlglot
from fastapi import FastAPI, HTTPException, Request
from google.genai import errors as genai_errors
from pydantic import BaseModel, Field, field_validator
from sqlglot import exp

from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.qa_agent import QAResult, answer_question
from app.schema import get_schema_descriptions

app = FastAPI(
    title="Data Question Answerer API",
    description="Natural-language to SQLite analytics API over the Indian E-Commerce dataset.",
    version="1.0.0",
)


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: Literal["ok"] = "ok"


class ColumnSchema(BaseModel):
    """Schema metadata for a single database column."""

    name: str
    type: str
    description: str = ""


class TableSchema(BaseModel):
    """Schema metadata and live row count for a single database table."""

    name: str
    description: str = ""
    row_count: int
    columns: list[ColumnSchema]


class SchemaResponse(BaseModel):
    """Structured database schema payload returned by GET /schema."""

    tables: list[TableSchema]
    total_tables: int
    total_rows: int


class AskRequest(BaseModel):
    """Request payload for POST /ask."""

    question: str = Field(..., description="Natural-language question about the dataset.")
    max_rows: int = Field(
        default=100,
        ge=1,
        le=10000,
        description="Maximum number of result rows to return (1-10000).",
    )

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must be a non-empty string.")
        return cleaned

    @field_validator("max_rows", mode="before")
    @classmethod
    def _reject_boolean_max_rows(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("max_rows must be an integer, not a boolean.")
        return value


def _get_db_path(request: Request) -> Path:
    """Resolve the active SQLite database path (supports test overrides via app.state)."""
    override = getattr(request.app.state, "db_path", None)
    return Path(override) if override is not None else DEFAULT_DB_PATH


def _extract_columns_from_ddl(
    table_name: str,
    ddl: Optional[str],
    db_path: Path,
) -> list[tuple[str, str]]:
    """Extract (column_name, sqlite_type) pairs from CREATE TABLE DDL or query metadata."""
    if ddl:
        try:
            tree = sqlglot.parse_one(ddl, read="sqlite")
            parsed_cols: list[tuple[str, str]] = []
            for col_def in tree.find_all(exp.ColumnDef):
                kind = col_def.args.get("kind")
                col_type = kind.sql(dialect="sqlite").upper() if kind else "TEXT"
                parsed_cols.append((col_def.name, col_type))
            if parsed_cols:
                return parsed_cols
        except sqlglot.errors.ParseError:
            pass

    safe_table = table_name.replace('"', '""')
    meta_res = run_readonly_query(
        f'SELECT * FROM "{safe_table}" LIMIT 0;',
        db_path=db_path,
    )
    return [(col, "TEXT") for col in meta_res["columns"]]


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    """Return service health status."""
    return HealthResponse(status="ok")


@app.get("/schema", response_model=SchemaResponse, tags=["Schema"])
def get_schema(request: Request) -> SchemaResponse:
    """Return all tables, live row counts, and column names/descriptions."""
    db_path = _get_db_path(request)
    if not db_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"SQLite database not found at {db_path}.",
        )

    try:
        table_rows = run_readonly_query(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name;",
            max_rows=100,
            db_path=db_path,
        )["rows"]

        ddl_by_table = {str(row[0]): row[1] for row in table_rows}
        schema_docs = get_schema_descriptions()

        ordered_names = [name for name in schema_docs if name in ddl_by_table]
        extra_names = sorted(name for name in ddl_by_table if name not in schema_docs)

        tables: list[TableSchema] = []
        total_rows = 0

        for table_name in ordered_names + extra_names:
            safe_table = table_name.replace('"', '""')
            count_res = run_readonly_query(
                f'SELECT COUNT(*) AS row_count FROM "{safe_table}";',
                max_rows=1,
                db_path=db_path,
            )
            row_count = int(count_res["rows"][0][0])
            total_rows += row_count

            table_doc = schema_docs.get(table_name)
            col_docs = table_doc["columns"] if table_doc else {}

            raw_cols = _extract_columns_from_ddl(
                table_name,
                ddl_by_table.get(table_name),
                db_path,
            )
            columns: list[ColumnSchema] = []
            for col_name, col_type in raw_cols:
                doc = col_docs.get(col_name)
                columns.append(
                    ColumnSchema(
                        name=col_name,
                        type=doc["type"] if doc else col_type,
                        description=doc["description"] if doc else "",
                    )
                )

            tables.append(
                TableSchema(
                    name=table_name,
                    description=table_doc["description"] if table_doc else "",
                    row_count=row_count,
                    columns=columns,
                )
            )

        return SchemaResponse(
            tables=tables,
            total_tables=len(tables),
            total_rows=total_rows,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except sqlite3.Error as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to inspect SQLite schema: {exc}",
        ) from exc


@app.post("/ask", response_model=QAResult, tags=["QA"])
def ask_question(payload: AskRequest, request: Request) -> QAResult:
    """Answer a natural-language question via the Gemini SQLite QA agent."""
    db_path = _get_db_path(request)
    if not db_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"SQLite database not found at {db_path}.",
        )

    override = getattr(request.app.state, "db_path", None)
    try:
        if override is not None:
            result = answer_question(
                question=payload.question,
                max_rows=payload.max_rows,
                db_path=db_path,
            )
        else:
            result = answer_question(
                question=payload.question,
                max_rows=payload.max_rows,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except genai_errors.APIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Upstream Gemini API error: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error answering question: {type(exc).__name__}: {exc}",
        ) from exc

    if isinstance(result, dict):
        result = QAResult.model_validate(result)

    if (
        result.status == "FAILED"
        and result.attempts == 0
        and result.error
        and "GEMINI_API_KEY is not set" in result.error
    ):
        raise HTTPException(status_code=503, detail=result.error)

    return result
