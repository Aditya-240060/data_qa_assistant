"""Load the 9 raw e-commerce CSV datasets into a local SQLite database."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ecommerce.db"

TABLE_CSV_MAP: dict[str, str] = {
    "customers": "indian_customers_dataset.csv",
    "geolocation": "indian_geolocation_dataset.csv",
    "order_items": "indian_order_items_dataset.csv",
    "order_payments": "indian_order_payments_dataset.csv",
    "order_reviews": "indian_order_reviews_dataset.csv",
    "orders": "indian_orders_dataset.csv",
    "products": "indian_products_dataset.csv",
    "sellers": "indian_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

INDEX_COLUMNS: tuple[str, ...] = (
    "order_id",
    "customer_id",
    "product_id",
    "seller_id",
    "product_category_name",
    "customer_zip_code_prefix",
    "seller_zip_code_prefix",
    "geolocation_zip_code_prefix",
)


def load_database(
    raw_dir: Path = DEFAULT_RAW_DIR,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, int]:
    """Load all 9 CSV files into SQLite, build join indexes, and return row counts."""
    raw_path = Path(raw_dir)
    target_db = Path(db_path)

    for table_name, filename in TABLE_CSV_MAP.items():
        csv_path = raw_path / filename
        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Missing CSV file for table '{table_name}': {csv_path}"
            )

    target_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target_db.with_name(f".{target_db.name}.tmp.{os.getpid()}")
    row_counts: dict[str, int] = {}

    try:
        conn = sqlite3.connect(tmp_db)
        try:
            for table_name, filename in TABLE_CSV_MAP.items():
                csv_path = raw_path / filename
                df = pd.read_csv(csv_path)
                df.to_sql(table_name, conn, if_exists="replace", index=False)

                for col in INDEX_COLUMNS:
                    if col in df.columns:
                        idx_name = f"idx_{table_name}_{col}"
                        conn.execute(
                            f'CREATE INDEX "{idx_name}" ON "{table_name}" ("{col}");'
                        )

                count = conn.execute(
                    f'SELECT COUNT(*) FROM "{table_name}";'
                ).fetchone()[0]
                row_counts[table_name] = int(count)

            conn.commit()
        finally:
            conn.close()

        os.replace(tmp_db, target_db)
    except Exception:
        if tmp_db.exists():
            tmp_db.unlink()
        raise

    return row_counts


def main() -> None:
    """CLI entry point to build data/ecommerce.db and print row counts."""
    row_counts = load_database()
    print(f"Loaded SQLite database: {DEFAULT_DB_PATH}")
    for table_name, count in row_counts.items():
        print(f"  {table_name}: {count:,} rows")


if __name__ == "__main__":
    main()
