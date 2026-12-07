"""Unit tests for the SQLite loader, read-only query helper, and schema guide."""

from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.db import DEFAULT_DB_PATH, run_readonly_query
from app.schema import get_schema_context
from scripts.load_db import DEFAULT_RAW_DIR, load_database

EXPECTED_TABLES = (
    "customers",
    "geolocation",
    "order_items",
    "order_payments",
    "order_reviews",
    "orders",
    "products",
    "sellers",
    "category_translation",
)


class TestEcommerceDatabase(unittest.TestCase):
    """Verify database loading, joins, row limits, read-only guards, and schema."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DEFAULT_DB_PATH.is_file():
            raise unittest.SkipTest(
                f"Database not built at {DEFAULT_DB_PATH}; run scripts/load_db.py first."
            )

    def test_all_nine_tables_have_nonzero_rows(self) -> None:
        result = run_readonly_query(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name;"
        )
        present_tables = {row[0] for row in result["rows"]}
        self.assertTrue(set(EXPECTED_TABLES).issubset(present_tables))

        for table in EXPECTED_TABLES:
            with self.subTest(table=table):
                count_res = run_readonly_query(f'SELECT COUNT(*) AS cnt FROM "{table}";')
                self.assertEqual(count_res["columns"], ["cnt"])
                self.assertEqual(len(count_res["rows"]), 1)
                self.assertGreater(count_res["rows"][0][0], 0)
                self.assertFalse(count_res["truncated"])

    def test_join_key_indexes_exist(self) -> None:
        idx_res = run_readonly_query(
            "SELECT tbl_name, name FROM sqlite_master WHERE type = 'index';"
        )
        indexed_pairs = {(row[0], row[1]) for row in idx_res["rows"]}
        required_indexes = {
            ("customers", "idx_customers_customer_id"),
            ("orders", "idx_orders_order_id"),
            ("orders", "idx_orders_customer_id"),
            ("order_items", "idx_order_items_order_id"),
            ("order_items", "idx_order_items_product_id"),
            ("order_items", "idx_order_items_seller_id"),
            ("order_payments", "idx_order_payments_order_id"),
            ("order_reviews", "idx_order_reviews_order_id"),
            ("products", "idx_products_product_id"),
            ("sellers", "idx_sellers_seller_id"),
        }
        self.assertTrue(required_indexes.issubset(indexed_pairs))

    def test_sample_joins_work(self) -> None:
        sql = """
        SELECT
            c.customer_state,
            ct.product_category_name_english AS category,
            COUNT(*) AS items_sold,
            ROUND(SUM(oi.price), 2) AS total_revenue,
            ROUND(AVG(r.review_score), 2) AS avg_review_score
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.product_id = p.product_id
        JOIN category_translation ct ON p.product_category_name = ct.product_category_name
        JOIN sellers s ON oi.seller_id = s.seller_id
        JOIN order_reviews r ON o.order_id = r.order_id
        WHERE o.order_status = 'delivered'
        GROUP BY c.customer_state, ct.product_category_name_english
        ORDER BY total_revenue DESC
        LIMIT 10;
        """
        res = run_readonly_query(sql)
        self.assertEqual(
            res["columns"],
            [
                "customer_state",
                "category",
                "items_sold",
                "total_revenue",
                "avg_review_score",
            ],
        )
        self.assertEqual(len(res["rows"]), 10)
        self.assertFalse(res["truncated"])
        for row in res["rows"]:
            self.assertIsInstance(row[0], str)
            self.assertIsInstance(row[1], str)
            self.assertGreater(row[2], 0)
            self.assertGreater(row[3], 0)
            self.assertGreaterEqual(row[4], 1.0)
            self.assertLessEqual(row[4], 5.0)

    def test_cte_join_with_payments(self) -> None:
        sql = """
        WITH item_totals AS (
            SELECT order_id, SUM(price + freight_value) AS order_item_total
            FROM order_items
            GROUP BY order_id
        ),
        payment_totals AS (
            SELECT order_id, SUM(payment_value) AS order_payment_total
            FROM order_payments
            GROUP BY order_id
        )
        SELECT o.order_id, it.order_item_total, pt.order_payment_total
        FROM orders o
        JOIN item_totals it ON o.order_id = it.order_id
        JOIN payment_totals pt ON o.order_id = pt.order_id
        LIMIT 5;
        """
        res = run_readonly_query(sql)
        self.assertEqual(
            res["columns"],
            ["order_id", "order_item_total", "order_payment_total"],
        )
        self.assertEqual(len(res["rows"]), 5)
        self.assertFalse(res["truncated"])

    def test_row_limiting_and_truncated_flag(self) -> None:
        default_res = run_readonly_query("SELECT order_id FROM orders;")
        self.assertEqual(default_res["columns"], ["order_id"])
        self.assertEqual(len(default_res["rows"]), 100)
        self.assertTrue(default_res["truncated"])

        small_res = run_readonly_query("SELECT order_id FROM orders;", max_rows=5)
        self.assertEqual(len(small_res["rows"]), 5)
        self.assertTrue(small_res["truncated"])

        # category_translation has exactly 20 rows: test boundary conditions
        exact_res = run_readonly_query(
            "SELECT product_category_name FROM category_translation;",
            max_rows=20,
        )
        self.assertEqual(len(exact_res["rows"]), 20)
        self.assertFalse(exact_res["truncated"])

        over_one_res = run_readonly_query(
            "SELECT product_category_name FROM category_translation;",
            max_rows=19,
        )
        self.assertEqual(len(over_one_res["rows"]), 19)
        self.assertTrue(over_one_res["truncated"])

        above_res = run_readonly_query(
            "SELECT product_category_name FROM category_translation;",
            max_rows=25,
        )
        self.assertEqual(len(above_res["rows"]), 20)
        self.assertFalse(above_res["truncated"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        for bad_sql in ("", "   \n\t "):
            with self.subTest(bad_sql=bad_sql):
                with self.assertRaises(ValueError):
                    run_readonly_query(bad_sql)

        for bad_limit in (0, -5, True):
            with self.subTest(bad_limit=bad_limit):
                with self.assertRaises(ValueError):
                    run_readonly_query("SELECT 1;", max_rows=bad_limit)

    def test_write_operations_blocked_by_readonly_connection(self) -> None:
        before_count = run_readonly_query("SELECT COUNT(*) FROM customers;")["rows"][0][0]

        write_statements = (
            "INSERT INTO customers VALUES ('TEST', 'UNIQ', 12345, 'Delhi', 'DL');",
            "UPDATE customers SET customer_city = 'TestCity' WHERE customer_id = 'CUST100000';",
            "DELETE FROM customers WHERE customer_id = 'CUST100000';",
            "DROP TABLE customers;",
            "CREATE TABLE hacked (id INTEGER);",
            "ALTER TABLE customers ADD COLUMN extra TEXT;",
        )
        for sql in write_statements:
            with self.subTest(sql=sql):
                with self.assertRaises(sqlite3.OperationalError):
                    run_readonly_query(sql)

        # Verify pragma tampering, attach, and multi-statement injection are blocked too
        with self.assertRaises(sqlite3.DatabaseError):
            run_readonly_query("PRAGMA query_only = OFF;")
        with self.assertRaises(sqlite3.DatabaseError):
            run_readonly_query("ATTACH DATABASE ':memory:' AS extra;")
        with self.assertRaises(sqlite3.ProgrammingError):
            run_readonly_query("SELECT 1; DROP TABLE customers;")

        after_count = run_readonly_query("SELECT COUNT(*) FROM customers;")["rows"][0][0]
        self.assertEqual(before_count, after_count)

    def test_schema_context_contains_tables_joins_and_values(self) -> None:
        context = get_schema_context()
        self.assertIsInstance(context, str)
        self.assertGreater(len(context), 500)

        for table in EXPECTED_TABLES:
            self.assertIn(table, context)

        for token in (
            "order_id",
            "customer_id",
            "product_id",
            "seller_id",
            "2023-01-01",
            "delivered",
            "UPI",
            "COD",
            "handbags",
            "product_name_lenght",
        ):
            self.assertIn(token, context)

    def test_load_database_idempotent_into_temp_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_db = Path(tmp_dir) / "test_ecommerce.db"
            counts_first = load_database(raw_dir=DEFAULT_RAW_DIR, db_path=tmp_db)
            counts_second = load_database(raw_dir=DEFAULT_RAW_DIR, db_path=tmp_db)
            self.assertEqual(set(counts_first.keys()), set(EXPECTED_TABLES))
            self.assertEqual(counts_first, counts_second)
            for table, count in counts_first.items():
                self.assertGreater(count, 0, msg=f"Table {table} had 0 rows")

            res = run_readonly_query(
                "SELECT COUNT(*) FROM orders;",
                db_path=tmp_db,
            )
            self.assertEqual(res["rows"][0][0], counts_first["orders"])


if __name__ == "__main__":
    unittest.main()
