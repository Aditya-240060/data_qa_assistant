"""Benchmark evaluation runner for the Data Question Answerer."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from app import qa_agent
from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.qa_agent import QAResult
from app.sql_guard import sanitize_sql

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "data" / "eval_questions.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "eval_results.json"


def ask_question(
    question: str,
    *,
    max_rows: int = 100,
    model: Optional[str] = None,
    db_path: Path | str | None = None,
    client: Any | None = None,
    skip_explanation: bool = False,
) -> QAResult:
    """Call the Data QA agent for a single evaluation question."""
    return qa_agent.answer_question(
        question=question,
        max_rows=max_rows,
        model=model,
        db_path=db_path,
        client=client,
        skip_explanation=skip_explanation,
    )


def load_eval_questions(questions_path: Path | str = DEFAULT_QUESTIONS_PATH) -> list[dict[str, Any]]:
    """Load evaluation questions from JSON."""
    path = Path(questions_path)
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return data


def _is_number(value: Any) -> bool:
    """Return True for int/float excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def values_match(
    actual: Any,
    expected: Any,
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 0.01,
) -> bool:
    """Compare two cell values, tolerating float rounding differences."""
    if actual is None or expected is None:
        return actual is None and expected is None

    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected

    if isinstance(actual, int) and isinstance(expected, int):
        return actual == expected

    if _is_number(actual) and _is_number(expected):
        actual_f = float(actual)
        expected_f = float(expected)
        if math.isnan(actual_f) or math.isnan(expected_f):
            return False
        return math.isclose(actual_f, expected_f, rel_tol=rel_tol, abs_tol=abs_tol)

    if isinstance(actual, str) and isinstance(expected, str):
        return actual.strip() == expected.strip()

    return actual == expected


def rows_match(
    actual_row: list[Any],
    expected_row: list[Any],
    *,
    rel_tol: float = 1e-4,
    abs_tol: float = 0.01,
) -> bool:
    """Compare two result rows positionally (ignoring column alias differences)."""
    if len(actual_row) != len(expected_row):
        return False
    return all(
        values_match(a_val, e_val, rel_tol=rel_tol, abs_tol=abs_tol)
        for a_val, e_val in zip(actual_row, expected_row)
    )


def compare_query_results(
    actual_rows: list[list[Any]],
    expected_rows: list[list[Any]],
    *,
    order_sensitive: bool = False,
    rel_tol: float = 1e-4,
    abs_tol: float = 0.01,
) -> bool:
    """Compare actual and expected query rows with float tolerance.

    Ignores column alias names completely. When `order_sensitive` is False,
    uses bipartite matching so row ordering differences do not fail grouped queries.
    """
    if len(actual_rows) != len(expected_rows):
        return False
    if not actual_rows:
        return True

    if all(
        rows_match(a_row, e_row, rel_tol=rel_tol, abs_tol=abs_tol)
        for a_row, e_row in zip(actual_rows, expected_rows)
    ):
        return True

    if order_sensitive:
        return False

    n = len(actual_rows)
    adj: list[list[int]] = [
        [
            j
            for j, e_row in enumerate(expected_rows)
            if rows_match(a_row, e_row, rel_tol=rel_tol, abs_tol=abs_tol)
        ]
        for a_row in actual_rows
    ]
    if any(not candidates for candidates in adj):
        return False

    match_to_actual = [-1] * n

    def _augment(i: int, seen: list[bool]) -> bool:
        for j in adj[i]:
            if seen[j]:
                continue
            seen[j] = True
            if match_to_actual[j] == -1 or _augment(match_to_actual[j], seen):
                match_to_actual[j] = i
                return True
        return False

    for i in range(n):
        if not _augment(i, [False] * n):
            return False
    return True


def execute_ground_truth(
    sql: str,
    *,
    max_rows: int = 100,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and execute a ground-truth SQL query on the read-only SQLite DB."""
    sanitized = sanitize_sql(sql, max_rows=max_rows)
    return run_readonly_query(sanitized, max_rows=max_rows, db_path=db_path)


def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Format benchmark evaluation metrics as a concise Markdown report."""
    total = summary["total_questions"]
    passed = summary["passed_questions"]
    acc_pct = summary["overall_accuracy"] * 100.0
    retried = summary["retried_questions"]
    retry_pct = summary["retry_rate"] * 100.0
    avg_lat = summary["avg_latency_seconds"]

    lines = [
        "# Data QA Benchmark Summary",
        "",
        f"- **Model**: `{summary['model']}`",
        f"- **Skip Explanation**: `{summary.get('skip_explanation', False)}`",
        f"- **Questions Evaluated**: {total}",
        f"- **Overall Accuracy**: {passed}/{total} ({acc_pct:.1f}%)",
        f"- **Retry Rate**: {retried}/{total} ({retry_pct:.1f}%)",
        f"- **Average Latency**: {avg_lat:.2f}s",
        "",
        "## Per-Category Accuracy",
        "",
        "| Category | Passed | Total | Accuracy |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, stats in summary["per_category"].items():
        cat_pct = stats["accuracy"] * 100.0
        lines.append(
            f"| {category} | {stats['passed']} | {stats['total']} | {cat_pct:.1f}% |"
        )
    return "\n".join(lines)


def run_evaluation(
    *,
    questions_path: Path | str = DEFAULT_QUESTIONS_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    limit: Optional[int] = None,
    model: Optional[str] = None,
    max_rows: int = 100,
    db_path: Path | str | None = None,
    client: Any | None = None,
    skip_explanation: bool = False,
) -> dict[str, Any]:
    """Run the benchmark evaluation and write results JSON."""
    if limit is not None and (isinstance(limit, bool) or limit <= 0):
        raise ValueError("limit must be a positive integer.")
    if isinstance(max_rows, bool) or max_rows <= 0:
        raise ValueError("max_rows must be a positive integer.")

    load_dotenv()
    resolved_model = model or os.getenv("GEMINI_MODEL") or qa_agent.DEFAULT_MODEL
    target_db = db_path if db_path is not None else DEFAULT_DB_PATH

    questions = load_eval_questions(questions_path)
    if limit is not None:
        questions = questions[:limit]

    total_questions = len(questions)
    results: list[dict[str, Any]] = []
    category_counts: dict[str, dict[str, int]] = {}
    latencies: list[float] = []
    retried_count = 0
    passed_count = 0

    for idx, item in enumerate(questions, start=1):
        qid = item["id"]
        category = item["category"]
        question_text = item["question"]
        expected_status = item.get("expected_status", "ANSWERED")
        gt_sql = item.get("ground_truth_sql")
        order_sensitive = bool(item.get("order_sensitive", False))

        if category not in category_counts:
            category_counts[category] = {"passed": 0, "total": 0}
        category_counts[category]["total"] += 1

        expected_columns: list[str] = []
        expected_rows: list[list[Any]] = []
        if expected_status == "ANSWERED":
            if not gt_sql:
                raise ValueError(f"Question {qid} is ANSWERED but missing ground_truth_sql.")
            gt_res = execute_ground_truth(gt_sql, max_rows=max_rows, db_path=target_db)
            expected_columns = gt_res["columns"]
            expected_rows = gt_res["rows"]

        t0 = time.perf_counter()
        ask_kwargs: dict[str, Any] = {
            "max_rows": max_rows,
            "model": model,
            "db_path": target_db,
            "client": client,
        }
        if skip_explanation:
            ask_kwargs["skip_explanation"] = True
        qa_res = ask_question(question_text, **ask_kwargs)
        latency = round(time.perf_counter() - t0, 4)
        latencies.append(latency)

        retried = qa_res.attempts > 1
        if retried:
            retried_count += 1

        passed = False
        failure_reason: Optional[str] = None
        if expected_status == "UNANSWERABLE":
            if qa_res.status == "UNANSWERABLE":
                passed = True
            else:
                failure_reason = (
                    f"Expected UNANSWERABLE, got {qa_res.status}"
                    + (f" ({qa_res.error})" if qa_res.error else "")
                )
        else:
            if qa_res.status != "ANSWERED":
                failure_reason = (
                    f"Expected ANSWERED, got {qa_res.status}"
                    + (f" ({qa_res.error})" if qa_res.error else "")
                )
            elif compare_query_results(
                qa_res.rows,
                expected_rows,
                order_sensitive=order_sensitive,
            ):
                passed = True
            else:
                failure_reason = (
                    f"Row mismatch: expected {len(expected_rows)} row(s), "
                    f"got {len(qa_res.rows)} row(s)."
                )

        if passed:
            passed_count += 1
            category_counts[category]["passed"] += 1

        verdict = "PASS" if passed else "FAIL"
        print(
            f"[{idx}/{total_questions}] {verdict} | {category} | "
            f"{latency:.1f}s | attempts={qa_res.attempts}",
            flush=True,
        )

        results.append(
            {
                "id": qid,
                "category": category,
                "question": question_text,
                "expected_status": expected_status,
                "actual_status": qa_res.status,
                "passed": passed,
                "retried": retried,
                "attempts": qa_res.attempts,
                "latency_seconds": latency,
                "generated_sql": qa_res.sql,
                "ground_truth_sql": gt_sql,
                "expected_columns": expected_columns,
                "expected_rows": expected_rows,
                "actual_columns": qa_res.columns,
                "actual_rows": qa_res.rows,
                "explanation": qa_res.explanation,
                "error": qa_res.error,
                "failure_reason": failure_reason,
            }
        )

    total = len(results)
    per_category = {
        cat: {
            "passed": counts["passed"],
            "total": counts["total"],
            "accuracy": round(counts["passed"] / counts["total"], 4)
            if counts["total"]
            else 0.0,
        }
        for cat, counts in category_counts.items()
    }
    summary = {
        "model": resolved_model,
        "skip_explanation": skip_explanation,
        "total_questions": total,
        "passed_questions": passed_count,
        "overall_accuracy": round(passed_count / total, 4) if total else 0.0,
        "retried_questions": retried_count,
        "retry_rate": round(retried_count / total, 4) if total else 0.0,
        "avg_latency_seconds": round(sum(latencies) / total, 4) if total else 0.0,
        "per_category": per_category,
    }

    payload = {"summary": summary, "results": results}
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)

    return payload


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running the Data QA evaluation benchmark."""
    parser = argparse.ArgumentParser(
        description="Evaluate the Data QA assistant on data/eval_questions.json."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N questions.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"Gemini model ID (default: {qa_agent.DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--questions",
        default=str(DEFAULT_QUESTIONS_PATH),
        help="Path to evaluation questions JSON file.",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Path to write full evaluation JSON results.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=100,
        help="Maximum rows fetched per query (default: 100).",
    )
    parser.add_argument(
        "--skip-explanation",
        action="store_true",
        help="Skip the narrative explanation LLM call to speed up SQL accuracy runs.",
    )
    args = parser.parse_args(argv)

    payload = run_evaluation(
        questions_path=args.questions,
        output_path=args.output,
        limit=args.limit,
        model=args.model,
        max_rows=args.max_rows,
        skip_explanation=args.skip_explanation,
    )
    print(format_markdown_summary(payload["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
