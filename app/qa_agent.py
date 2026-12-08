"""Gemini-powered natural-language to SQLite Data Question Answerer."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Literal, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, Field
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.schema import get_schema_context
from app.sql_guard import UnsafeSQLError, sanitize_sql

DEFAULT_MODEL = "gemini-3.5-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"
_MODEL_FALLBACKS: dict[str, str] = {
    DEFAULT_MODEL: FALLBACK_MODEL,
    FALLBACK_MODEL: DEFAULT_MODEL,
}
DEFAULT_REQUEST_TIMEOUT_MS = 30_000
_MAX_TRANSIENT_ATTEMPTS = 3
_TRANSIENT_STATUS_CODES = frozenset({429, 503})
_TRANSIENT_STATUS_NAMES = frozenset({"UNAVAILABLE", "RESOURCE_EXHAUSTED"})
_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)

QAStatus = Literal["ANSWERED", "UNANSWERABLE", "FAILED"]


class SQLPlan(BaseModel):
    """Structured SQL planning response returned by Gemini."""

    can_answer: bool = Field(
        description="True if the question can be answered from the schema, else False."
    )
    reason: str = Field(
        description="Brief rationale for the query plan or why the question cannot be answered."
    )
    sql: Optional[str] = Field(
        default=None,
        description="Single read-only SQLite SELECT/CTE query when can_answer is True.",
    )


class QAResult(BaseModel):
    """Final structured result returned by the Data Question Answerer."""

    question: str
    status: QAStatus
    sql: Optional[str] = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    truncated: bool = False
    attempts: int = 0
    explanation: str = ""
    error: Optional[str] = None


def _is_transient_gemini_error(exc: BaseException) -> bool:
    """Return True for HTTP 429 or 503 transient errors from Gemini."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in _TRANSIENT_STATUS_CODES:
        return True
    if isinstance(exc, genai_errors.APIError):
        return getattr(exc, "status", None) in _TRANSIENT_STATUS_NAMES
    return getattr(exc, "status", None) in _TRANSIENT_STATUS_NAMES


def _is_timeout_error(exc: BaseException) -> bool:
    """Return True for request or socket timeout exceptions."""
    if isinstance(exc, TimeoutError):
        return True
    return any(cls.__name__ == "TimeoutException" for cls in type(exc).__mro__)


def _is_failover_error(exc: BaseException) -> bool:
    """Return True when an error warrants model failover or fallback summary."""
    return _is_transient_gemini_error(exc) or _is_timeout_error(exc)


def _get_fallback_model(model: str) -> Optional[str]:
    """Return the paired fallback model between flash and flash-lite, if applicable."""
    return _MODEL_FALLBACKS.get(model)


def _log_retry_attempt(retry_state: Any) -> None:
    """Print a brief status line before sleeping for a transient Gemini retry."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    model = retry_state.kwargs.get("model", "unknown")
    sleep_s = retry_state.next_action.sleep if retry_state.next_action else 0.0
    err_label = type(exc).__name__ if exc is not None else "Error"
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    detail = f"{err_label}({code})" if code else err_label
    print(
        f"[qa_agent] Transient error ({detail}) on {model}; "
        f"retrying ({retry_state.attempt_number + 1}/{_MAX_TRANSIENT_ATTEMPTS}) "
        f"in {sleep_s:.1f}s...",
        file=sys.stderr,
        flush=True,
    )


@retry(
    retry=retry_if_exception(_is_transient_gemini_error),
    wait=wait_exponential(multiplier=1, min=1, max=4),
    stop=stop_after_attempt(_MAX_TRANSIENT_ATTEMPTS),
    before_sleep=_log_retry_attempt,
    reraise=True,
)
def _generate_content_with_retry(
    client: Any,
    *,
    model: str,
    contents: str,
    config: genai_types.GenerateContentConfig,
) -> Any:
    """Call Gemini generate_content with exponential backoff on 429/503 errors."""
    return client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )


def _generate_content_with_fallback(
    client: Any,
    *,
    model: str,
    contents: str,
    config: genai_types.GenerateContentConfig,
) -> tuple[Any, str]:
    """Call Gemini with retries, falling back between flash and flash-lite on 429/503."""
    try:
        response = _generate_content_with_retry(
            client,
            model=model,
            contents=contents,
            config=config,
        )
        return response, model
    except Exception as primary_exc:
        if not _is_failover_error(primary_exc):
            raise
        fallback_model = _get_fallback_model(model)
        if not fallback_model:
            raise
        reason = (
            "timed out"
            if _is_timeout_error(primary_exc)
            else f"failed after {_MAX_TRANSIENT_ATTEMPTS} attempts"
        )
        print(
            f"[qa_agent] {model} {reason}; falling back to {fallback_model}...",
            file=sys.stderr,
            flush=True,
        )
        response = _generate_content_with_retry(
            client,
            model=fallback_model,
            contents=contents,
            config=config,
        )
        return response, fallback_model


def _create_client() -> genai.Client:
    """Load .env and create a google-genai Client with a 30s timeout and no SDK retry loop."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to your environment or .env file."
        )
    http_options = genai_types.HttpOptions(
        timeout=DEFAULT_REQUEST_TIMEOUT_MS,
        retry_options=genai_types.HttpRetryOptions(attempts=1),
    )
    return genai.Client(api_key=api_key, http_options=http_options)


def _parse_sql_plan(response: Any) -> SQLPlan:
    """Extract and validate a SQLPlan from a Gemini structured response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, SQLPlan):
        return parsed
    if isinstance(parsed, dict):
        return SQLPlan.model_validate(parsed)

    text = (getattr(response, "text", None) or "").strip()
    if not text:
        raise ValueError("Gemini returned an empty response while planning SQL.")
    return SQLPlan.model_validate_json(text)


def _strip_sql_fences(sql: Optional[str]) -> str:
    """Remove optional markdown code fences around generated SQL."""
    if not sql:
        return ""
    stripped = sql.strip()
    match = _CODE_FENCE_RE.match(stripped)
    return match.group(1).strip() if match else stripped


def _request_sql_plan(
    client: Any,
    *,
    model: str,
    schema_context: str,
    question: str,
    max_rows: int,
    failed_sql: Optional[str] = None,
    error_message: Optional[str] = None,
    used_model_out: Optional[list[str]] = None,
) -> SQLPlan:
    """Ask Gemini to generate (or self-correct) a SQLite query plan."""
    system_instruction = (
        "You are a precise SQLite data analyst for an Indian e-commerce database.\n"
        "Use ONLY the tables, columns, join keys, and values documented below.\n"
        f"Write a single read-only SQLite SELECT (or WITH ... SELECT) query with at most {max_rows} rows.\n"
        "If the user's question cannot be answered using the provided database schema "
        "(e.g., asks for missing concepts, external live data, predictions, or non-existent fields), "
        "set can_answer=false, explain clearly in reason, and set sql=null.\n\n"
        f"{schema_context}"
    )

    if failed_sql is None and error_message is None:
        prompt = f"Question: {question}"
    else:
        prompt = (
            f"Question: {question}\n\n"
            f"Your previous SQL attempt failed validation or execution.\n"
            f"Failed SQL:\n{failed_sql}\n\n"
            f"Exact Error:\n{error_message}\n\n"
            "Fix the SQLite query so it is valid, read-only, uses exact table/column names, "
            "and accurately answers the question. If it truly cannot be answered from the schema, "
            "set can_answer=false and explain why."
        )

    config = genai_types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=SQLPlan,
    )
    response, used_model = _generate_content_with_fallback(
        client,
        model=model,
        contents=prompt,
        config=config,
    )
    if used_model_out is not None:
        used_model_out.append(used_model)
    return _parse_sql_plan(response)


def _format_fallback_value(value: Any) -> str:
    """Format a scalar query result value deterministically for fallback summaries."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:,}"
    return str(value)


def _build_fallback_explanation(
    *,
    columns: list[str],
    rows: list[list[Any]],
    truncated: bool,
) -> str:
    """Build a deterministic summary grounded in query rows if LLM explanation fails."""
    row_count = len(rows)
    if row_count == 0:
        return (
            "Query executed successfully, and no matching records were found. "
            "(Summary generated without AI because the explanation service was temporarily unavailable.)"
        )

    trunc_note = (
        f" Note: results were truncated at {row_count:,} rows by the row limit."
        if truncated
        else ""
    )
    fallback_note = (
        " (Summary generated deterministically because the AI explanation service "
        "was temporarily unavailable.)"
    )

    if row_count == 1:
        row_pairs = ", ".join(
            f"{col}: {_format_fallback_value(val)}"
            for col, val in zip(columns, rows[0])
        )
        return f"Query returned 1 row ({row_pairs}).{trunc_note}{fallback_note}"

    preview_limit = 3
    preview_items: list[str] = []
    for idx, row in enumerate(rows[:preview_limit], start=1):
        row_pairs = ", ".join(
            f"{col}={_format_fallback_value(val)}"
            for col, val in zip(columns, row)
        )
        preview_items.append(f"[{idx}] {row_pairs}")

    remaining = row_count - len(preview_items)
    more_note = f"; ... (+{remaining:,} more rows in table)" if remaining > 0 else ""
    col_list = ", ".join(columns)
    return (
        f"Query returned {row_count:,} rows (columns: {col_list}). "
        f"Sample results: {'; '.join(preview_items)}{more_note}.{trunc_note}{fallback_note}"
    )


def _generate_explanation(
    client: Any,
    *,
    model: str,
    question: str,
    sql: str,
    columns: list[str],
    rows: list[list[Any]],
    truncated: bool,
    used_model_out: Optional[list[str]] = None,
) -> str:
    """Ask Gemini for a concise answer grounded strictly in the query output."""
    payload = {
        "question": question,
        "executed_sql": sql,
        "columns": columns,
        "row_count": len(rows),
        "truncated": truncated,
        "rows": rows,
    }
    system_instruction = (
        "You are a concise data analyst summarizing SQLite query results for a user.\n"
        "Rules:\n"
        "1. Base every number, category, city, and claim STRICTLY on the provided JSON rows.\n"
        "2. Never invent, estimate, or extrapolate missing values.\n"
        "3. If rows is empty, clearly say that no matching records were found.\n"
        "4. If truncated is true, explicitly note that results were capped at the returned rows.\n"
        "5. Keep the response concise and in plain English."
    )
    config = genai_types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=0.1,
    )
    response, used_model = _generate_content_with_fallback(
        client,
        model=model,
        contents=f"Query result payload:\n{json.dumps(payload, ensure_ascii=False)}",
        config=config,
    )
    if used_model_out is not None:
        used_model_out.append(used_model)
    return (getattr(response, "text", None) or "").strip()


def answer_question(
    question: str,
    max_rows: int = 100,
    max_retries: int = 2,
    model: Optional[str] = None,
    db_path: Path | str | None = None,
    client: Any | None = None,
    skip_explanation: bool = False,
) -> QAResult:
    """Answer a natural-language question over the e-commerce SQLite database."""
    if not isinstance(question, str) or not question.strip():
        return QAResult(
            question=question if isinstance(question, str) else "",
            status="FAILED",
            error="Question must be a non-empty string.",
        )
    if isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer.")

    if model is None:
        load_dotenv()
    active_model = model or os.getenv("GEMINI_MODEL") or DEFAULT_MODEL
    target_db = db_path if db_path is not None else DEFAULT_DB_PATH
    schema_context = get_schema_context()

    try:
        active_client = client if client is not None else _create_client()
        used_models: list[str] = []
        plan = _request_sql_plan(
            active_client,
            model=active_model,
            schema_context=schema_context,
            question=question.strip(),
            max_rows=max_rows,
            used_model_out=used_models,
        )
        if used_models:
            active_model = used_models[-1]
    except Exception as exc:
        return QAResult(
            question=question,
            status="FAILED",
            error=f"{type(exc).__name__}: {exc}",
        )

    if not plan.can_answer:
        return QAResult(
            question=question,
            status="UNANSWERABLE",
            attempts=0,
            explanation=plan.reason,
        )

    candidate_sql = _strip_sql_fences(plan.sql)
    last_error: Optional[str] = None
    last_sql: Optional[str] = candidate_sql or None
    total_allowed_attempts = 1 + max_retries

    for attempt in range(1, total_allowed_attempts + 1):
        try:
            sanitized_sql = sanitize_sql(candidate_sql, max_rows=max_rows)
            last_sql = sanitized_sql
            query_res = run_readonly_query(
                sanitized_sql,
                max_rows=max_rows,
                db_path=target_db,
            )
        except (UnsafeSQLError, sqlite3.Error, ValueError, FileNotFoundError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            last_sql = candidate_sql or last_sql

            if attempt >= total_allowed_attempts:
                return QAResult(
                    question=question,
                    status="FAILED",
                    sql=last_sql,
                    attempts=attempt,
                    error=last_error,
                )

            print(
                f"[qa_agent] SQL attempt {attempt}/{total_allowed_attempts} failed "
                f"({type(exc).__name__}); retrying SQL generation...",
                file=sys.stderr,
                flush=True,
            )

            try:
                retry_models: list[str] = []
                retry_plan = _request_sql_plan(
                    active_client,
                    model=active_model,
                    schema_context=schema_context,
                    question=question.strip(),
                    max_rows=max_rows,
                    failed_sql=last_sql or "",
                    error_message=last_error,
                    used_model_out=retry_models,
                )
                if retry_models:
                    active_model = retry_models[-1]
            except Exception as llm_exc:
                return QAResult(
                    question=question,
                    status="FAILED",
                    sql=last_sql,
                    attempts=attempt,
                    error=f"{type(llm_exc).__name__}: {llm_exc}",
                )

            if not retry_plan.can_answer:
                return QAResult(
                    question=question,
                    status="UNANSWERABLE",
                    sql=last_sql,
                    attempts=attempt,
                    explanation=retry_plan.reason,
                )

            candidate_sql = _strip_sql_fences(retry_plan.sql)
            continue

        if skip_explanation:
            return QAResult(
                question=question,
                status="ANSWERED",
                sql=sanitized_sql,
                columns=query_res["columns"],
                rows=query_res["rows"],
                truncated=query_res["truncated"],
                attempts=attempt,
                explanation="",
            )

        try:
            explanation = _generate_explanation(
                active_client,
                model=active_model,
                question=question.strip(),
                sql=sanitized_sql,
                columns=query_res["columns"],
                rows=query_res["rows"],
                truncated=query_res["truncated"],
            )
        except Exception as llm_exc:
            if _is_failover_error(llm_exc):
                explanation = _build_fallback_explanation(
                    columns=query_res["columns"],
                    rows=query_res["rows"],
                    truncated=query_res["truncated"],
                )
            else:
                return QAResult(
                    question=question,
                    status="FAILED",
                    sql=sanitized_sql,
                    columns=query_res["columns"],
                    rows=query_res["rows"],
                    truncated=query_res["truncated"],
                    attempts=attempt,
                    error=f"{type(llm_exc).__name__}: {llm_exc}",
                )

        return QAResult(
            question=question,
            status="ANSWERED",
            sql=sanitized_sql,
            columns=query_res["columns"],
            rows=query_res["rows"],
            truncated=query_res["truncated"],
            attempts=attempt,
            explanation=explanation,
        )

    return QAResult(
        question=question,
        status="FAILED",
        sql=last_sql,
        attempts=total_allowed_attempts,
        error=last_error or "Unknown execution failure.",
    )


def _format_cli_output(result: QAResult) -> str:
    """Format a QAResult cleanly for terminal display."""
    lines = [
        f"Status: {result.status} (attempts: {result.attempts})",
    ]
    if result.sql:
        lines.append(f"SQL: {result.sql}")
    if result.explanation:
        lines.append(f"Answer: {result.explanation}")
    if result.columns:
        lines.append(
            f"Rows ({len(result.rows)}{', truncated' if result.truncated else ''}): "
            f"columns={result.columns}"
        )
        for row in result.rows[:10]:
            lines.append(f"  {row}")
        if len(result.rows) > 10:
            lines.append(f"  ... ({len(result.rows) - 10} more rows)")
    if result.error:
        lines.append(f"Error: {result.error}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: python -m app.qa_agent \"your question\"."""
    parser = argparse.ArgumentParser(
        description="Ask a natural-language question about data/ecommerce.db."
    )
    parser.add_argument("question", help="Natural-language question to answer.")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=100,
        help="Maximum rows to fetch from SQLite (default: 100).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Maximum SQL self-correction retries (default: 2).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--skip-explanation",
        action="store_true",
        help="Skip the narrative explanation LLM call after SQL execution.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw QAResult JSON instead of formatted text.",
    )
    args = parser.parse_args(argv)

    result = answer_question(
        args.question,
        max_rows=args.max_rows,
        max_retries=args.max_retries,
        model=args.model,
        skip_explanation=args.skip_explanation,
    )
    if args.json:
        print(result.model_dump_json(indent=2))
    else:
        print(_format_cli_output(result))

    return 0 if result.status != "FAILED" else 1


if __name__ == "__main__":
    sys.exit(main())
