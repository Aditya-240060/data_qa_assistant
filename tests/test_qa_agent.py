"""Offline unit tests for sql_guard and qa_agent (with mocked Gemini calls)."""

from __future__ import annotations

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from google.genai import errors as genai_errors

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import qa_agent
from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.qa_agent import QAResult, SQLPlan, answer_question
from app.sql_guard import UnsafeSQLError, sanitize_sql


class _FakeModels:
    """Sequential mock for client.models.generate_content."""

    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if not self._responses:
            raise AssertionError("Unexpected extra call to generate_content")
        next_item = self._responses.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def _make_fake_client(*responses: object) -> SimpleNamespace:
    return SimpleNamespace(models=_FakeModels(list(responses)))


class TestSQLGuard(unittest.TestCase):
    """Verify sqlglot validation, injection blocking, CTE allowance, and LIMIT caps."""

    def test_rejects_empty_and_comment_only_queries(self) -> None:
        for bad in ("", "   \n\t ", ";", "-- comment only"):
            with self.subTest(sql=bad):
                with self.assertRaises(UnsafeSQLError):
                    sanitize_sql(bad)

    def test_rejects_multi_statement_injection(self) -> None:
        for bad in (
            "SELECT 1; DROP TABLE orders;",
            "SELECT * FROM orders; DELETE FROM customers",
            "SELECT 1; SELECT 2",
        ):
            with self.subTest(sql=bad):
                with self.assertRaises(UnsafeSQLError):
                    sanitize_sql(bad)

    def test_rejects_destructive_and_admin_statements(self) -> None:
        blocked = (
            "INSERT INTO orders VALUES ('1', '2', 'delivered', '', '', '', '', '', 1, 0)",
            "UPDATE orders SET order_status = 'canceled'",
            "DELETE FROM orders",
            "DROP TABLE orders",
            "ALTER TABLE orders ADD COLUMN extra TEXT",
            "CREATE TABLE hack (id INT)",
            "REPLACE INTO category_translation VALUES ('a', 'b')",
            "PRAGMA query_only = OFF",
            "PRAGMA table_info(orders)",
            "ATTACH DATABASE 'other.db' AS other",
            "DETACH DATABASE other",
            "VACUUM",
            "SELECT * INTO new_orders FROM orders",
        )
        for bad in blocked:
            with self.subTest(sql=bad):
                with self.assertRaises(UnsafeSQLError):
                    sanitize_sql(bad)

    def test_rejects_writable_cte(self) -> None:
        for bad in (
            "WITH d AS (DELETE FROM orders) SELECT * FROM d",
            "WITH i AS (INSERT INTO customers VALUES ('a', 'b', 1, 'c', 'd') RETURNING *) SELECT * FROM i",
        ):
            with self.subTest(sql=bad):
                with self.assertRaises(UnsafeSQLError):
                    sanitize_sql(bad)

    def test_allows_select_and_cte_and_enforces_limit(self) -> None:
        no_limit = sanitize_sql("SELECT order_id FROM orders")
        self.assertIn("LIMIT 100", no_limit.upper())

        cte_sql = sanitize_sql(
            "WITH delivered AS (SELECT order_id FROM orders WHERE order_status = 'delivered') "
            "SELECT * FROM delivered"
        )
        self.assertTrue(cte_sql.upper().startswith("WITH DELIVERED"))
        self.assertIn("LIMIT 100", cte_sql.upper())

        union_sql = sanitize_sql(
            "SELECT customer_id FROM customers UNION SELECT customer_id FROM orders LIMIT 250"
        )
        self.assertIn("LIMIT 100", union_sql.upper())

        over_limit = sanitize_sql("SELECT order_id FROM orders LIMIT 500", max_rows=100)
        self.assertIn("LIMIT 100", over_limit.upper())
        self.assertNotIn("500", over_limit)

        negative_limit = sanitize_sql("SELECT order_id FROM orders LIMIT -1", max_rows=50)
        self.assertIn("LIMIT 50", negative_limit.upper())

        preserved = sanitize_sql("SELECT order_id FROM orders LIMIT 15", max_rows=100)
        self.assertIn("LIMIT 15", preserved.upper())
        self.assertNotIn("LIMIT 100", preserved.upper())


class TestQAAgent(unittest.TestCase):
    """Verify answer_question behavior with offline mocked Gemini responses."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.is_file():
            raise unittest.SkipTest(
                f"Database not built at {DEFAULT_DB_PATH}; run scripts/load_db.py first."
            )

    def test_happy_path_executes_sql_and_explains_results(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count orders grouped by order_status.",
                sql="SELECT order_status, COUNT(*) AS order_count FROM orders GROUP BY order_status ORDER BY order_count DESC",
            )
        )
        explain_resp = SimpleNamespace(
            text="There are 19,042 delivered, 492 shipped, and 466 canceled orders."
        )
        client = _make_fake_client(plan_resp, explain_resp)

        result = answer_question("How many orders are there by status?", client=client)

        self.assertIsInstance(result, QAResult)
        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.columns, ["order_status", "order_count"])
        self.assertEqual(
            result.rows,
            [["delivered", 19042], ["shipped", 492], ["canceled", 466]],
        )
        self.assertFalse(result.truncated)
        self.assertIn("19,042", result.explanation)
        self.assertIsNone(result.error)
        self.assertEqual(len(client.models.calls), 2)
        self.assertEqual(client.models.calls[0]["model"], "gemini-3.5-flash")

    def test_unanswerable_question_skips_sqlite_execution(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=False,
                reason="The database does not contain weather or supplier inventory stock levels.",
                sql=None,
            )
        )
        client = _make_fake_client(plan_resp)

        with patch("app.qa_agent.run_readonly_query", wraps=run_readonly_query) as mock_query:
            result = answer_question(
                "What was the weather in Mumbai when orders were placed?",
                client=client,
            )

        mock_query.assert_not_called()
        self.assertEqual(result.status, "UNANSWERABLE")
        self.assertEqual(result.attempts, 0)
        self.assertIsNone(result.sql)
        self.assertEqual(result.rows, [])
        self.assertIn("weather", result.explanation.lower())
        self.assertEqual(len(client.models.calls), 1)

    def test_self_corrects_after_sqlite_error_and_succeeds(self) -> None:
        bad_plan = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Initial attempt with wrong column name.",
                sql="SELECT nonexistent_column FROM orders",
            )
        )
        fixed_plan = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Corrected column count.",
                sql="SELECT COUNT(*) AS total_orders FROM orders",
            )
        )
        explain_resp = SimpleNamespace(text="There are 20,000 total orders.")
        client = _make_fake_client(bad_plan, fixed_plan, explain_resp)

        result = answer_question("How many total orders are there?", client=client)

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.rows, [[20000]])
        self.assertEqual(result.explanation, "There are 20,000 total orders.")
        self.assertIsNone(result.error)

        # Confirm the retry prompt included both failed SQL and exact SQLite error
        retry_prompt = str(client.models.calls[1]["contents"])
        self.assertIn("nonexistent_column", retry_prompt)
        self.assertIn("no such column: nonexistent_column", retry_prompt)

    def test_self_corrects_after_unsafe_sql_error(self) -> None:
        unsafe_plan = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Invalid destructive query.",
                sql="DROP TABLE orders",
            )
        )
        fixed_plan = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Safe read-only query.",
                sql="SELECT COUNT(*) AS cnt FROM customers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 8,000 customers.")
        client = _make_fake_client(unsafe_plan, fixed_plan, explain_resp)

        with patch("app.qa_agent.run_readonly_query", wraps=run_readonly_query) as mock_query:
            result = answer_question("How many customers are there?", client=client)

        self.assertEqual(mock_query.call_count, 1)
        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.attempts, 2)
        self.assertEqual(result.rows, [[8000]])
        retry_prompt = str(client.models.calls[1]["contents"])
        self.assertIn("UnsafeSQLError", retry_prompt)

    def test_stops_cleanly_after_max_retries(self) -> None:
        bad_1 = SimpleNamespace(
            parsed=SQLPlan(can_answer=True, reason="try 1", sql="SELECT bad_1 FROM orders")
        )
        bad_2 = SimpleNamespace(
            parsed=SQLPlan(can_answer=True, reason="try 2", sql="SELECT bad_2 FROM orders")
        )
        bad_3 = SimpleNamespace(
            parsed=SQLPlan(can_answer=True, reason="try 3", sql="SELECT bad_3 FROM orders")
        )
        client = _make_fake_client(bad_1, bad_2, bad_3)

        result = answer_question("Broken query test", max_retries=2, client=client)

        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.attempts, 3)  # 1 initial + 2 retries
        self.assertEqual(len(client.models.calls), 3)
        self.assertIsNotNone(result.error)
        self.assertIn("no such column: bad_3", result.error or "")

    def test_transient_503_429_retries_with_backoff(self) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Service Unavailable", "status": "UNAVAILABLE"}}
        )
        err_429 = genai_errors.ClientError(
            429, {"error": {"message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}}
        )
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count sellers.",
                sql="SELECT COUNT(*) AS seller_count FROM sellers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 1,000 sellers.")
        client = _make_fake_client(err_503, err_429, plan_resp, explain_resp)

        sleep_calls: list[float] = []
        original_sleep = qa_agent._generate_content_with_retry.retry.sleep
        qa_agent._generate_content_with_retry.retry.sleep = sleep_calls.append
        try:
            result = answer_question("How many sellers are there?", client=client)
        finally:
            qa_agent._generate_content_with_retry.retry.sleep = original_sleep

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.rows, [[1000]])
        self.assertEqual(len(sleep_calls), 2)
        self.assertLess(sleep_calls[0], sleep_calls[1])  # exponential increase

    def test_falls_back_from_flash_to_flash_lite_after_transient_retries(self) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Service Unavailable", "status": "UNAVAILABLE"}}
        )
        err_429 = genai_errors.ClientError(
            429, {"error": {"message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}}
        )
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count sellers.",
                sql="SELECT COUNT(*) AS seller_count FROM sellers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 1,000 sellers.")
        # 3 transient failures exhaust gemini-3.5-flash, then fallback flash-lite succeeds
        client = _make_fake_client(
            err_503, err_503, err_429, plan_resp, explain_resp
        )

        stderr = io.StringIO()
        original_sleep = qa_agent._generate_content_with_retry.retry.sleep
        qa_agent._generate_content_with_retry.retry.sleep = lambda _: None
        try:
            with redirect_stderr(stderr):
                result = answer_question("How many sellers are there?", client=client)
        finally:
            qa_agent._generate_content_with_retry.retry.sleep = original_sleep

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.rows, [[1000]])
        self.assertEqual(result.explanation, "There are 1,000 sellers.")
        models_called = [call["model"] for call in client.models.calls]
        self.assertEqual(
            models_called,
            [
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
            ],
        )
        stderr_out = stderr.getvalue()
        self.assertIn("retrying", stderr_out.lower())
        self.assertIn("falling back to gemini-3.5-flash-lite", stderr_out)

    def test_falls_back_from_flash_lite_to_flash_after_transient_retries(self) -> None:
        err_429 = genai_errors.ClientError(
            429, {"error": {"message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}}
        )
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count customers.",
                sql="SELECT COUNT(*) AS customer_count FROM customers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 8,000 customers.")
        client = _make_fake_client(
            err_429, err_429, err_429, plan_resp, explain_resp
        )

        original_sleep = qa_agent._generate_content_with_retry.retry.sleep
        qa_agent._generate_content_with_retry.retry.sleep = lambda _: None
        try:
            with redirect_stderr(io.StringIO()):
                result = answer_question(
                    "How many customers are there?",
                    model="gemini-3.5-flash-lite",
                    client=client,
                )
        finally:
            qa_agent._generate_content_with_retry.retry.sleep = original_sleep

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.rows, [[8000]])
        models_called = [call["model"] for call in client.models.calls]
        self.assertEqual(
            models_called,
            [
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
            ],
        )

    def test_non_transient_error_does_not_trigger_fallback(self) -> None:
        err_400 = genai_errors.ClientError(
            400, {"error": {"message": "Invalid argument", "status": "INVALID_ARGUMENT"}}
        )
        client = _make_fake_client(err_400)

        result = answer_question("How many sellers are there?", client=client)

        self.assertEqual(result.status, "FAILED")
        self.assertEqual(len(client.models.calls), 1)
        self.assertIn("ClientError", result.error or "")

    def test_explanation_succeeds_via_model_fallback_without_degrading(self) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Service Unavailable", "status": "UNAVAILABLE"}}
        )
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count sellers.",
                sql="SELECT COUNT(*) AS seller_count FROM sellers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 1,000 sellers in the database.")
        client = _make_fake_client(
            plan_resp, err_503, err_503, err_503, explain_resp
        )

        original_sleep = qa_agent._generate_content_with_retry.retry.sleep
        qa_agent._generate_content_with_retry.retry.sleep = lambda _: None
        try:
            with redirect_stderr(io.StringIO()):
                result = answer_question("How many sellers are there?", client=client)
        finally:
            qa_agent._generate_content_with_retry.retry.sleep = original_sleep

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.explanation, "There are 1,000 sellers in the database.")
        self.assertIsNone(result.error)
        self.assertEqual(
            [c["model"] for c in client.models.calls],
            [
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
            ],
        )

    def test_explanation_transient_failure_degrades_gracefully_to_answered(self) -> None:
        err_503 = genai_errors.ServerError(
            503, {"error": {"message": "Service Unavailable", "status": "UNAVAILABLE"}}
        )
        err_429 = genai_errors.ClientError(
            429, {"error": {"message": "Rate limited", "status": "RESOURCE_EXHAUSTED"}}
        )
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count orders grouped by status.",
                sql=(
                    "SELECT order_status, COUNT(*) AS order_count "
                    "FROM orders GROUP BY order_status ORDER BY order_count DESC"
                ),
            )
        )
        # SQL planning succeeds, then explanation fails all 3 attempts on both models
        client = _make_fake_client(
            plan_resp,
            err_503,
            err_503,
            err_503,
            err_429,
            err_429,
            err_429,
        )

        original_sleep = qa_agent._generate_content_with_retry.retry.sleep
        qa_agent._generate_content_with_retry.retry.sleep = lambda _: None
        try:
            with redirect_stderr(io.StringIO()):
                result = answer_question("How many orders are there by status?", client=client)
        finally:
            qa_agent._generate_content_with_retry.retry.sleep = original_sleep

        self.assertEqual(result.status, "ANSWERED")
        self.assertIsNone(result.error)
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.columns, ["order_status", "order_count"])
        self.assertEqual(
            result.rows,
            [["delivered", 19042], ["shipped", 492], ["canceled", 466]],
        )
        self.assertIn("3 rows", result.explanation)
        self.assertIn("delivered", result.explanation)
        self.assertIn("19,042", result.explanation)
        self.assertIn("temporarily unavailable", result.explanation.lower())
        self.assertEqual(
            [c["model"] for c in client.models.calls],
            [
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
                "gemini-3.5-flash-lite",
            ],
        )

    def test_create_client_sets_timeout_and_disables_sdk_retries(self) -> None:
        with (
            patch("app.qa_agent.load_dotenv"),
            patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True),
        ):
            client = qa_agent._create_client()

        http_opts = client._api_client._http_options
        self.assertEqual(http_opts.timeout, 30_000)
        self.assertIsNotNone(http_opts.retry_options)
        self.assertEqual(http_opts.retry_options.attempts, 1)
        self.assertEqual(client._api_client._retry.stop.max_attempt_number, 1)

    def test_explanation_fallback_formats_single_truncated_and_empty_results(self) -> None:
        single_msg = qa_agent._build_fallback_explanation(
            columns=["total_orders"],
            rows=[[20000]],
            truncated=True,
        )
        self.assertIn("1 row", single_msg)
        self.assertIn("total_orders: 20,000", single_msg)
        self.assertIn("truncated", single_msg.lower())

        empty_msg = qa_agent._build_fallback_explanation(
            columns=["order_id"],
            rows=[],
            truncated=False,
        )
        self.assertIn("no matching records", empty_msg.lower())

    def test_explanation_non_transient_failure_still_marks_failed(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count sellers.",
                sql="SELECT COUNT(*) AS seller_count FROM sellers",
            )
        )
        err_400 = genai_errors.ClientError(
            400, {"error": {"message": "Invalid argument", "status": "INVALID_ARGUMENT"}}
        )
        client = _make_fake_client(plan_resp, err_400)

        result = answer_question("How many sellers are there?", client=client)

        self.assertEqual(result.status, "FAILED")
        self.assertEqual(result.rows, [[1000]])
        self.assertIsNotNone(result.error)
        self.assertIn("ClientError", result.error or "")

    def test_skip_explanation_skips_second_llm_call(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count orders.",
                sql="SELECT COUNT(*) AS total_orders FROM orders",
            )
        )
        client = _make_fake_client(plan_resp)

        result = answer_question(
            "How many total orders are there?",
            client=client,
            skip_explanation=True,
        )

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.attempts, 1)
        self.assertEqual(result.rows, [[20000]])
        self.assertEqual(result.explanation, "")
        self.assertIsNone(result.error)
        self.assertEqual(len(client.models.calls), 1)

    def test_timeout_fails_over_immediately_without_retrying_hung_model(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Count sellers.",
                sql="SELECT COUNT(*) AS seller_count FROM sellers",
            )
        )
        explain_resp = SimpleNamespace(text="There are 1,000 sellers.")
        client = _make_fake_client(TimeoutError("Read timed out"), plan_resp, explain_resp)

        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = answer_question("How many sellers are there?", client=client)

        self.assertEqual(result.status, "ANSWERED")
        self.assertEqual(result.rows, [[1000]])
        self.assertEqual(
            [c["model"] for c in client.models.calls],
            ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"],
        )
        self.assertIn("timed out", stderr.getvalue())

    def test_cli_json_output(self) -> None:
        fake_res = QAResult(
            question="How many orders?",
            status="ANSWERED",
            sql="SELECT COUNT(*) FROM orders LIMIT 100",
            columns=["COUNT(*)"],
            rows=[[20000]],
            truncated=False,
            attempts=1,
            explanation="There are 20,000 orders.",
        )
        stdout = io.StringIO()
        with patch("app.qa_agent.answer_question", return_value=fake_res) as mock_ans:
            with redirect_stdout(stdout):
                exit_code = qa_agent.main(["--json", "How many orders?"])

        self.assertEqual(exit_code, 0)
        mock_ans.assert_called_once()
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["status"], "ANSWERED")
        self.assertEqual(payload["rows"], [[20000]])


if __name__ == "__main__":
    unittest.main()
