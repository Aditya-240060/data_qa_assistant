"""Offline unit tests for FastAPI endpoints (app/main.py) and Streamlit UI helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import DEFAULT_DB_PATH
from app.main import app
from app.qa_agent import QAResult, SQLPlan
from ui.app import SAMPLE_QUESTIONS, build_auto_chart, fetch_schema, get_chart_spec

EXPECTED_TABLES = {
    "customers",
    "geolocation",
    "order_items",
    "order_payments",
    "order_reviews",
    "orders",
    "products",
    "sellers",
    "category_translation",
}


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


class TestFastAPIBackend(unittest.TestCase):
    """Verify /health, /schema, and /ask using FastAPI TestClient offline."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.is_file():
            raise unittest.SkipTest(
                f"Database not built at {DEFAULT_DB_PATH}; run scripts/load_db.py first."
            )

    def setUp(self) -> None:
        app.state.db_path = None
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.state.db_path = None

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_schema_endpoint_returns_all_nine_tables_and_descriptions(self) -> None:
        resp = self.client.get("/schema")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["total_tables"], 9)
        self.assertEqual(data["total_rows"], 114287)
        self.assertEqual(len(data["tables"]), 9)

        tables_by_name = {table["name"]: table for table in data["tables"]}
        self.assertEqual(set(tables_by_name.keys()), EXPECTED_TABLES)

        self.assertEqual(tables_by_name["orders"]["row_count"], 20000)
        self.assertEqual(tables_by_name["customers"]["row_count"], 8000)
        self.assertEqual(tables_by_name["order_items"]["row_count"], 40001)
        self.assertEqual(tables_by_name["category_translation"]["row_count"], 20)

        for name, table in tables_by_name.items():
            with self.subTest(table=name):
                self.assertGreater(table["row_count"], 0)
                self.assertTrue(table["description"])
                self.assertGreater(len(table["columns"]), 0)
                for col in table["columns"]:
                    self.assertTrue(col["name"])
                    self.assertTrue(col["type"])
                    self.assertTrue(col["description"])

        orders_cols = {c["name"]: c for c in tables_by_name["orders"]["columns"]}
        self.assertIn("order_id", orders_cols)
        self.assertIn("Primary key for orders", orders_cols["order_id"]["description"])

    def test_schema_endpoint_returns_503_when_db_missing(self) -> None:
        app.state.db_path = Path("/tmp/nonexistent_ecommerce_db_for_test.db")
        resp = self.client.get("/schema")
        self.assertEqual(resp.status_code, 503)
        self.assertIn("not found", resp.json()["detail"].lower())

    def test_ask_answered_end_to_end_with_mocked_gemini(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Aggregate orders by status.",
                sql=(
                    "SELECT order_status, COUNT(*) AS order_count "
                    "FROM orders GROUP BY order_status ORDER BY order_count DESC"
                ),
            )
        )
        explain_resp = SimpleNamespace(
            text="There are 19,042 delivered, 492 shipped, and 466 canceled orders."
        )
        fake_client = _make_fake_client(plan_resp, explain_resp)

        with patch("app.qa_agent._create_client", return_value=fake_client):
            resp = self.client.post(
                "/ask",
                json={"question": "How many orders are in each order_status?"},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ANSWERED")
        self.assertEqual(body["attempts"], 1)
        self.assertEqual(body["columns"], ["order_status", "order_count"])
        self.assertEqual(
            body["rows"],
            [["delivered", 19042], ["shipped", 492], ["canceled", 466]],
        )
        self.assertFalse(body["truncated"])
        self.assertIn("19,042", body["explanation"])
        self.assertIsNone(body["error"])
        self.assertIn("LIMIT 100", body["sql"].upper())

    def test_ask_respects_max_rows_and_preserves_truncated_flag(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Fetch order IDs.",
                sql="SELECT order_id FROM orders ORDER BY order_id",
            )
        )
        explain_resp = SimpleNamespace(text="Returned the first 5 order IDs.")
        fake_client = _make_fake_client(plan_resp, explain_resp)

        with patch("app.qa_agent._create_client", return_value=fake_client):
            resp = self.client.post(
                "/ask",
                json={"question": "List order IDs", "max_rows": 5},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ANSWERED")
        self.assertEqual(len(body["rows"]), 5)
        self.assertIn("LIMIT 5", body["sql"].upper())

        truncated_result = QAResult(
            question="List order IDs",
            status="ANSWERED",
            sql="SELECT order_id FROM orders LIMIT 5",
            columns=["order_id"],
            rows=[["ORD1"], ["ORD2"], ["ORD3"], ["ORD4"], ["ORD5"]],
            truncated=True,
            attempts=1,
            explanation="Returned 5 rows (truncated).",
        )
        with patch("app.main.answer_question", return_value=truncated_result):
            resp_trunc = self.client.post(
                "/ask",
                json={"question": "List order IDs", "max_rows": 5},
            )
        self.assertEqual(resp_trunc.status_code, 200)
        self.assertTrue(resp_trunc.json()["truncated"])

    def test_ask_unanswerable_question_returns_qa_result(self) -> None:
        plan_resp = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=False,
                reason="Weather forecasts and warehouse stock levels are not in the schema.",
                sql=None,
            )
        )
        fake_client = _make_fake_client(plan_resp)

        with patch("app.qa_agent._create_client", return_value=fake_client):
            resp = self.client.post(
                "/ask",
                json={"question": "What was the weather in Mumbai?"},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "UNANSWERABLE")
        self.assertEqual(body["attempts"], 0)
        self.assertIsNone(body["sql"])
        self.assertEqual(body["rows"], [])
        self.assertIn("weather", body["explanation"].lower())

    def test_ask_failed_after_sql_retries_returns_qa_result(self) -> None:
        bad = SimpleNamespace(
            parsed=SQLPlan(
                can_answer=True,
                reason="Bad column",
                sql="SELECT missing_col FROM orders",
            )
        )
        fake_client = _make_fake_client(bad, bad, bad)

        with patch("app.qa_agent._create_client", return_value=fake_client):
            resp = self.client.post("/ask", json={"question": "Broken SQL test"})

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "FAILED")
        self.assertEqual(body["attempts"], 3)
        self.assertIn("missing_col", body["error"])

    def test_ask_validation_errors_return_422(self) -> None:
        invalid_payloads = [
            {},
            {"question": ""},
            {"question": "   \t\n "},
            {"question": "How many orders?", "max_rows": 0},
            {"question": "How many orders?", "max_rows": -10},
            {"question": "How many orders?", "max_rows": True},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                resp = self.client.post("/ask", json=payload)
                self.assertEqual(resp.status_code, 422)

    def test_ask_error_status_codes(self) -> None:
        # Missing database -> 503
        app.state.db_path = Path("/tmp/nonexistent_ecommerce_db_for_test.db")
        resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 503)
        app.state.db_path = None

        # Missing GEMINI_API_KEY returned by agent -> 503
        missing_key_result = QAResult(
            question="How many orders?",
            status="FAILED",
            error="RuntimeError: GEMINI_API_KEY is not set. Add it to your environment or .env file.",
        )
        with patch("app.main.answer_question", return_value=missing_key_result):
            resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 503)

        # ValueError -> 400
        with patch("app.main.answer_question", side_effect=ValueError("Bad parameter")):
            resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 400)

        # FileNotFoundError -> 503
        with patch("app.main.answer_question", side_effect=FileNotFoundError("DB missing")):
            resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 503)

        # Upstream Gemini APIError -> 502
        api_err = genai_errors.ServerError(
            503, {"error": {"message": "Unavailable", "status": "UNAVAILABLE"}}
        )
        with patch("app.main.answer_question", side_effect=api_err):
            resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 502)

        # Unexpected exception -> 500
        with patch("app.main.answer_question", side_effect=RuntimeError("boom")):
            resp = self.client.post("/ask", json={"question": "How many orders?"})
        self.assertEqual(resp.status_code, 500)


class TestAutoChartAndStreamlitUI(unittest.TestCase):
    """Verify Auto-Chart rules and Streamlit UI rendering via AppTest."""

    def test_sample_questions_cover_required_patterns(self) -> None:
        self.assertGreaterEqual(len(SAMPLE_QUESTIONS), 5)
        self.assertLessEqual(len(SAMPLE_QUESTIONS), 6)
        tags = " ".join(tag.lower() for tag, _ in SAMPLE_QUESTIONS)
        self.assertIn("aggregation", tags)
        self.assertIn("join", tags)
        self.assertIn("trend", tags)
        self.assertIn("unanswerable", tags)

    def test_auto_chart_selects_bar_for_categorical_and_line_for_dates(self) -> None:
        cat_df = pd.DataFrame(
            {
                "payment_type": ["UPI", "credit_card", "COD"],
                "tx_count": [3796, 3745, 3561],
                "total_value": [8000000.0, 7900000.0, 7400000.0],
            }
        )
        bar_spec = get_chart_spec(cat_df, "ANSWERED")
        self.assertIsNotNone(bar_spec)
        self.assertEqual(bar_spec["chart_type"], "bar")
        self.assertEqual(bar_spec["x_col"], "payment_type")
        self.assertEqual(bar_spec["numeric_cols"], ["tx_count", "total_value"])

        bar_fig = build_auto_chart(cat_df, "ANSWERED", metric_col="total_value")
        self.assertIsNotNone(bar_fig)
        self.assertEqual(bar_fig.data[0].type, "bar")
        self.assertEqual(list(bar_fig.data[0].y), [8000000.0, 7900000.0, 7400000.0])

        # Date labels should sort chronologically without changing their display.
        date_cases = [
            (
                ["2023-03", "2023-01", "2023-02"],
                ["2023-01", "2023-02", "2023-03"],
            ),
            (
                ["January 2024", "December 2023"],
                ["December 2023", "January 2024"],
            ),
            (["2024-Q1", "2023-Q4"], ["2023-Q4", "2024-Q1"]),
            (["2024-W01", "2023-W52"], ["2023-W52", "2024-W01"]),
        ]
        for date_labels, expected_labels in date_cases:
            with self.subTest(date_labels=date_labels):
                date_df = pd.DataFrame(
                    {"month": date_labels, "order_count": range(len(date_labels))}
                )
                line_spec = get_chart_spec(date_df, "ANSWERED")
                self.assertIsNotNone(line_spec)
                self.assertEqual(line_spec["chart_type"], "line")
                line_fig = build_auto_chart(date_df, "ANSWERED")
                self.assertIsNotNone(line_fig)
                self.assertEqual(line_fig.data[0].type, "scatter")
                self.assertEqual(list(line_fig.data[0].x), expected_labels)
                expected_counts = dict(zip(date_labels, range(len(date_labels))))
                self.assertEqual(
                    list(line_fig.data[0].y),
                    [expected_counts[label] for label in expected_labels],
                )

    def test_auto_chart_respects_boundaries_and_status(self) -> None:
        valid_df = pd.DataFrame({"city": ["Mumbai", "Pune"], "orders": [686, 682]})
        self.assertIsNone(build_auto_chart(valid_df, "UNANSWERABLE"))
        self.assertIsNone(build_auto_chart(valid_df, "FAILED"))

        one_row = pd.DataFrame({"city": ["Mumbai"], "orders": [686]})
        self.assertIsNone(build_auto_chart(one_row, "ANSWERED"))

        thirty_one_rows = pd.DataFrame(
            {"city": [f"City {i}" for i in range(31)], "orders": list(range(31))}
        )
        self.assertIsNone(build_auto_chart(thirty_one_rows, "ANSWERED"))

        two_cats = pd.DataFrame(
            {"state": ["MH", "TN"], "city": ["Mumbai", "Chennai"], "orders": [10, 20]}
        )
        self.assertIsNone(build_auto_chart(two_cats, "ANSWERED"))

        no_numeric = pd.DataFrame({"state": ["MH", "TN"], "city": ["Mumbai", "Chennai"]})
        self.assertIsNone(build_auto_chart(no_numeric, "ANSWERED"))

    def test_streamlit_app_renders_and_handles_sample_question_click(self) -> None:
        schema_payload = {
            "tables": [
                {
                    "name": "orders",
                    "description": "1 row per order",
                    "row_count": 20000,
                    "columns": [
                        {
                            "name": "order_id",
                            "type": "TEXT",
                            "description": "Unique order ID.",
                        }
                    ],
                }
            ],
            "total_tables": 1,
            "total_rows": 20000,
        }
        ask_payload_answered = {
            "question": SAMPLE_QUESTIONS[0][1],
            "status": "ANSWERED",
            "sql": "SELECT payment_type, COUNT(*) AS tx_count FROM order_payments GROUP BY payment_type LIMIT 100",
            "columns": ["payment_type", "tx_count"],
            "rows": [["UPI", 3796], ["credit_card", 3745], ["COD", 3561]],
            "truncated": True,
            "attempts": 1,
            "explanation": "UPI leads with 3,796 transactions.",
            "error": None,
        }
        ask_payload_unanswerable = {
            "question": SAMPLE_QUESTIONS[-1][1],
            "status": "UNANSWERABLE",
            "sql": None,
            "columns": [],
            "rows": [],
            "truncated": False,
            "attempts": 0,
            "explanation": "Weather data is not stored in this database.",
            "error": None,
        }

        def fake_get(url: str, timeout: int = 5) -> SimpleNamespace:
            if url.endswith("/health"):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {"status": "ok"},
                    raise_for_status=lambda: None,
                )
            if url.endswith("/schema"):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: schema_payload,
                    raise_for_status=lambda: None,
                )
            raise AssertionError(f"Unexpected GET URL: {url}")

        def fake_post(url: str, json: dict, timeout: int = 90) -> SimpleNamespace:
            self.assertTrue(url.endswith("/ask"))
            payload = (
                ask_payload_unanswerable
                if "weather" in json["question"].lower()
                else ask_payload_answered
            )
            return SimpleNamespace(
                status_code=200,
                json=lambda: payload,
            )

        fetch_schema.clear()
        with (
            patch("requests.get", side_effect=fake_get),
            patch("requests.post", side_effect=fake_post),
        ):
            at = AppTest.from_file(str(PROJECT_ROOT / "ui" / "app.py"))
            at.run(timeout=15)
            self.assertFalse(at.exception)

            # Click the first sample question button in the sidebar
            sample_btn = next(
                b for b in at.sidebar.button if b.key == "sample_question_0"
            )
            sample_btn.click().run(timeout=15)
            self.assertFalse(at.exception)

            markdown_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("UPI leads with 3,796 transactions.", markdown_text)
            self.assertGreaterEqual(len(at.dataframe), 1)
            self.assertGreaterEqual(len(at.warning), 1)
            self.assertGreaterEqual(len(at.code), 1)
            self.assertGreaterEqual(len(at.get("download_button")), 1)
            self.assertGreaterEqual(len(at.get("plotly_chart")), 1)

            # Submit an unanswerable question via chat input
            at.chat_input[0].set_value("What was the weather in Mumbai?").run(timeout=15)
            self.assertFalse(at.exception)
            markdown_text = "\n".join(m.value for m in at.markdown)
            self.assertIn("Weather data is not stored in this database.", markdown_text)


if __name__ == "__main__":
    unittest.main()
