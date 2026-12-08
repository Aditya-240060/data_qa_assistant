"""Offline unit tests for data/eval_questions.json and evaluate.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import evaluate
from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.qa_agent import SQLPlan
from app.sql_guard import sanitize_sql


class _FakeModels:
    """Mock for client.models.generate_content driven by a callback."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model=model, contents=contents, config=config, call_index=len(self.calls))


class TestEvalDatasetAndGroundTruth(unittest.TestCase):
    """Validate data/eval_questions.json structure and execute every ground_truth_sql."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.is_file():
            raise unittest.SkipTest(
                f"Database not built at {DEFAULT_DB_PATH}; run scripts/load_db.py first."
            )

    def test_at_least_30_questions_and_balanced_categories(self) -> None:
        questions = evaluate.load_eval_questions()
        self.assertGreaterEqual(len(questions), 30)
        self.assertEqual(len(questions), 35)

        ids = [q["id"] for q in questions]
        self.assertEqual(len(ids), len(set(ids)))

        category_counts = Counter(q["category"] for q in questions)
        self.assertEqual(
            dict(category_counts),
            {
                "aggregations_and_totals": 7,
                "date_status_value_filters": 7,
                "multi_table_joins": 10,
                "top_n_and_grouped": 6,
                "unanswerable_traps": 5,
            },
        )

        status_counts = Counter(q["expected_status"] for q in questions)
        self.assertEqual(status_counts["ANSWERED"], 30)
        self.assertEqual(status_counts["UNANSWERABLE"], 5)

    def test_all_ground_truth_sql_queries_execute_cleanly(self) -> None:
        questions = evaluate.load_eval_questions()
        answerable = [q for q in questions if q["expected_status"] == "ANSWERED"]
        self.assertEqual(len(answerable), 30)

        for item in answerable:
            with self.subTest(id=item["id"]):
                gt_sql = item["ground_truth_sql"]
                self.assertIsInstance(gt_sql, str)
                self.assertTrue(gt_sql.strip())

                sanitized = sanitize_sql(gt_sql, max_rows=100)
                res = run_readonly_query(sanitized, max_rows=100)
                self.assertGreater(len(res["columns"]), 0)
                self.assertGreater(len(res["rows"]), 0)
                self.assertFalse(res["truncated"])

        traps = [q for q in questions if q["expected_status"] == "UNANSWERABLE"]
        for trap in traps:
            with self.subTest(id=trap["id"]):
                self.assertIsNone(trap["ground_truth_sql"])


class TestEvaluationComparisonLogic(unittest.TestCase):
    """Verify result comparison handles float rounding, aliases, ordering, and edge cases."""

    def test_values_match_tolerates_float_rounding_but_rejects_int_mismatch(self) -> None:
        self.assertTrue(evaluate.values_match(3655790.460000001, 3655790.46))
        self.assertTrue(evaluate.values_match(4.8012, 4.8))
        self.assertTrue(evaluate.values_match(20000, 20000.0))
        self.assertTrue(evaluate.values_match(" delivered ", "delivered"))
        self.assertTrue(evaluate.values_match(None, None))

        # Exact integer mismatch must fail
        self.assertFalse(evaluate.values_match(19042, 19043))
        # Meaningful float difference must fail
        self.assertFalse(evaluate.values_match(0.20, 0.24))
        # Booleans and ints must not conflate
        self.assertFalse(evaluate.values_match(True, 1))
        self.assertFalse(evaluate.values_match(None, 0))

    def test_compare_query_results_handles_aliases_and_unordered_rows(self) -> None:
        # Column aliases differ (not part of row lists) and row order differs
        expected_rows = [
            ["UPI", 3796, 8052449.45],
            ["credit_card", 3745, 7838912.56],
            ["COD", 3561, 7511084.83],
        ]
        actual_rows_reordered_with_float_noise = [
            ["COD", 3561, 7511084.834],
            ["UPI", 3796, 8052449.449999999],
            ["credit_card", 3745, 7838912.560000002],
        ]

        self.assertTrue(
            evaluate.compare_query_results(
                actual_rows_reordered_with_float_noise,
                expected_rows,
                order_sensitive=False,
            )
        )
        self.assertFalse(
            evaluate.compare_query_results(
                actual_rows_reordered_with_float_noise,
                expected_rows,
                order_sensitive=True,
            )
        )
        self.assertFalse(
            evaluate.compare_query_results(
                expected_rows[:2],
                expected_rows,
                order_sensitive=False,
            )
        )


class TestEvaluateRunnerOffline(unittest.TestCase):
    """Verify evaluate.py runner, --limit/--model CLI flags, and JSON/Markdown outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.is_file():
            raise unittest.SkipTest(
                f"Database not built at {DEFAULT_DB_PATH}; run scripts/load_db.py first."
            )

    def test_run_evaluation_with_mocked_gemini_handles_answered_retry_and_traps(self) -> None:
        mini_questions = [
            {
                "id": "t1",
                "category": "aggregations_and_totals",
                "question": "How many total orders are in the orders table?",
                "expected_status": "ANSWERED",
                "ground_truth_sql": "SELECT COUNT(*) AS total_orders FROM orders;",
                "order_sensitive": False,
            },
            {
                "id": "t2",
                "category": "aggregations_and_totals",
                "question": "What is the total item price across order_items?",
                "expected_status": "ANSWERED",
                "ground_truth_sql": "SELECT ROUND(SUM(price), 2) AS total_price FROM order_items;",
                "order_sensitive": False,
            },
            {
                "id": "t3",
                "category": "unanswerable_traps",
                "question": "What was the weather temperature in Mumbai?",
                "expected_status": "UNANSWERABLE",
                "ground_truth_sql": None,
                "order_sensitive": False,
            },
        ]

        retry_once = {"done": False}

        def handler(*, model: str, contents: str, config: object, call_index: int) -> SimpleNamespace:
            self.assertEqual(model, "gemini-3.5-flash-lite")
            if "Query result payload:" in contents:
                return SimpleNamespace(text="Summary grounded in rows.")

            # First SQL attempt for t1 fails intentionally to verify retry rate tracking
            if "total orders" in contents.lower() and not retry_once["done"]:
                retry_once["done"] = True
                return SimpleNamespace(
                    parsed=SQLPlan(
                        can_answer=True,
                        reason="Bad column on first try.",
                        sql="SELECT wrong_col FROM orders",
                    )
                )
            if "total orders" in contents.lower():
                return SimpleNamespace(
                    parsed=SQLPlan(
                        can_answer=True,
                        reason="Count orders.",
                        sql="SELECT COUNT(*) AS aliased_order_cnt FROM orders",
                    )
                )
            if "total item price" in contents.lower():
                # Unrounded SUM(price) tests float tolerance against ROUND(SUM(price), 2)
                return SimpleNamespace(
                    parsed=SQLPlan(
                        can_answer=True,
                        reason="Unrounded sum with alias.",
                        sql="SELECT SUM(price) AS unrounded_sum FROM order_items",
                    )
                )
            if "weather" in contents.lower():
                return SimpleNamespace(
                    parsed=SQLPlan(
                        can_answer=False,
                        reason="Weather data is not available in the database.",
                        sql=None,
                    )
                )
            raise AssertionError(f"Unexpected prompt: {contents}")

        fake_client = SimpleNamespace(models=_FakeModels(handler))

        with tempfile.TemporaryDirectory() as tmp_dir:
            q_path = Path(tmp_dir) / "questions.json"
            out_path = Path(tmp_dir) / "eval_results.json"
            q_path.write_text(json.dumps(mini_questions), encoding="utf-8")

            stdout = io.StringIO()
            with patch("app.qa_agent._create_client", return_value=fake_client):
                with redirect_stdout(stdout):
                    exit_code = evaluate.main(
                        [
                            "--questions",
                            str(q_path),
                            "--output",
                            str(out_path),
                            "--model",
                            "gemini-3.5-flash-lite",
                        ]
                    )

            self.assertEqual(exit_code, 0)
            self.assertTrue(out_path.is_file())
            written = json.loads(out_path.read_text(encoding="utf-8"))

            summary = written["summary"]
            self.assertEqual(summary["model"], "gemini-3.5-flash-lite")
            self.assertEqual(summary["total_questions"], 3)
            self.assertEqual(summary["passed_questions"], 3)
            self.assertEqual(summary["overall_accuracy"], 1.0)
            self.assertEqual(summary["retried_questions"], 1)
            self.assertAlmostEqual(summary["retry_rate"], 1 / 3, places=3)
            self.assertGreaterEqual(summary["avg_latency_seconds"], 0.0)
            self.assertEqual(
                summary["per_category"]["aggregations_and_totals"]["accuracy"],
                1.0,
            )
            self.assertEqual(
                summary["per_category"]["unanswerable_traps"]["accuracy"],
                1.0,
            )

            markdown_out = stdout.getvalue()
            self.assertIn("[1/3] PASS | aggregations_and_totals |", markdown_out)
            self.assertIn("attempts=2", markdown_out)
            self.assertIn("[3/3] PASS | unanswerable_traps |", markdown_out)
            self.assertIn("Overall Accuracy", markdown_out)
            self.assertIn("Per-Category Accuracy", markdown_out)
            self.assertIn("Retry Rate", markdown_out)
            self.assertIn("Average Latency", markdown_out)
            self.assertIn("gemini-3.5-flash-lite", markdown_out)

    def test_limit_option_restricts_evaluated_questions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "limited_results.json"
            fake_plan = SimpleNamespace(
                parsed=SQLPlan(
                    can_answer=True,
                    reason="Count orders.",
                    sql="SELECT COUNT(*) AS cnt FROM orders",
                )
            )
            fake_explain = SimpleNamespace(text="20,000 orders.")
            fake_client = SimpleNamespace(
                models=_FakeModels(
                    lambda **kwargs: fake_explain
                    if str(kwargs.get("contents", "")).startswith("Query result payload:")
                    else fake_plan
                )
            )

            stdout = io.StringIO()
            with patch("app.qa_agent._create_client", return_value=fake_client):
                with redirect_stdout(stdout):
                    exit_code = evaluate.main(
                        ["--limit", "2", "--output", str(out_path)]
                    )

            self.assertEqual(exit_code, 0)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(written["summary"]["total_questions"], 2)
            self.assertEqual(len(written["results"]), 2)
            self.assertEqual(written["results"][0]["id"], "q01")
            self.assertEqual(written["results"][1]["id"], "q02")

    def test_run_evaluation_records_row_mismatches_and_trap_failures(self) -> None:
        mini_questions = [
            {
                "id": "f1",
                "category": "aggregations_and_totals",
                "question": "How many total orders are in the orders table?",
                "expected_status": "ANSWERED",
                "ground_truth_sql": "SELECT COUNT(*) AS total_orders FROM orders;",
                "order_sensitive": False,
            },
            {
                "id": "f2",
                "category": "unanswerable_traps",
                "question": "What was the weather in Mumbai?",
                "expected_status": "UNANSWERABLE",
                "ground_truth_sql": None,
                "order_sensitive": False,
            },
        ]

        def handler(*, model: str, contents: str, config: object, call_index: int) -> SimpleNamespace:
            if "Query result payload:" in contents:
                return SimpleNamespace(text="Summary.")
            # Both questions return wrong SQL / wrong status
            return SimpleNamespace(
                parsed=SQLPlan(
                    can_answer=True,
                    reason="Count customers instead.",
                    sql="SELECT COUNT(*) AS cnt FROM customers",
                )
            )

        fake_client = SimpleNamespace(models=_FakeModels(handler))
        with tempfile.TemporaryDirectory() as tmp_dir:
            q_path = Path(tmp_dir) / "questions.json"
            out_path = Path(tmp_dir) / "eval_results.json"
            q_path.write_text(json.dumps(mini_questions), encoding="utf-8")

            with patch("app.qa_agent._create_client", return_value=fake_client):
                payload = evaluate.run_evaluation(
                    questions_path=q_path,
                    output_path=out_path,
                )

            self.assertEqual(payload["summary"]["total_questions"], 2)
            self.assertEqual(payload["summary"]["passed_questions"], 0)
            self.assertEqual(payload["summary"]["overall_accuracy"], 0.0)
            self.assertFalse(payload["results"][0]["passed"])
            self.assertIn("Row mismatch", payload["results"][0]["failure_reason"])
            self.assertFalse(payload["results"][1]["passed"])
            self.assertIn("Expected UNANSWERABLE", payload["results"][1]["failure_reason"])

    def test_skip_explanation_flag_skips_narrative_llm_call(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count orders.",
                sql="SELECT COUNT(*) AS total_orders FROM orders",
            )
        )
        fake_client = SimpleNamespace(models=_FakeModels(lambda **_: plan_resp))

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "skip_explain_results.json"
            stdout = io.StringIO()
            with patch("app.qa_agent._create_client", return_value=fake_client):
                with redirect_stdout(stdout):
                    exit_code = evaluate.main(
                        ["--limit", "1", "--skip-explanation", "--output", str(out_path)]
                    )

            self.assertEqual(exit_code, 0)
            self.assertEqual(len(fake_client.models.calls), 1)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertTrue(written["summary"]["skip_explanation"])
            self.assertEqual(written["summary"]["passed_questions"], 1)
            self.assertEqual(written["results"][0]["explanation"], "")
            self.assertIn("[1/1] PASS | aggregations_and_totals |", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
