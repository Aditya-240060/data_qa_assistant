"""Plain-English schema context for LLM SQL generation over data/ecommerce.db."""

from __future__ import annotations

import re
from typing import TypedDict

SCHEMA_CONTEXT = """
SQLite E-Commerce Database Schema Guide (Indian E-Commerce Dataset)
==================================================================

1. Dataset Overview & Date Range
--------------------------------
- Database: SQLite (`data/ecommerce.db`), 9 tables, 114,287 total rows, zero NULL values across all tables.
- Purchase date range (`orders.order_purchase_timestamp`): 2023-01-01 01:00:00 to 2024-12-01 23:00:00.
- Full timestamp span across delivery and review events: 2023-01-01 01:00:00 to 2024-12-17 00:00:00.
- All timestamps are stored as ISO-like TEXT strings (`YYYY-MM-DD HH:MM:SS`), compatible with SQLite date functions such as `substr(col, 1, 7)` or `strftime('%Y-%m', col)`.

2. Tables and Columns
---------------------

Table `orders` (20,000 rows; 1 row per order)
- `order_id` (TEXT): Unique order identifier (e.g., `ORD500000`). Primary key for orders.
- `customer_id` (TEXT): Foreign key referencing `customers.customer_id` (7,348 distinct customers placed orders).
- `order_status` (TEXT): Fulfillment status. Exact values: `'delivered'` (19,042), `'shipped'` (492), `'canceled'` (466).
- `order_purchase_timestamp` (TEXT): When the order was placed (`2023-01-01 01:00:00` to `2024-12-01 23:00:00`).
- `order_approved_at` (TEXT): When payment was approved (`2023-01-01 05:00:00` to `2024-12-02 10:00:00`).
- `order_delivered_carrier_date` (TEXT): When handed over to the shipping carrier (`2023-01-01 03:00:00` to `2024-12-13 00:00:00`).
- `order_delivered_customer_date` (TEXT): Customer delivery timestamp (`2023-01-02 03:00:00` to `2024-12-14 00:00:00`). Note: populated even for `shipped`/`canceled` rows, so filter `order_status = 'delivered'` for completed deliveries.
- `order_estimated_delivery_date` (TEXT): Promised delivery deadline (`2023-01-03 03:00:00` to `2024-12-08 08:00:00`).
- `delivery_time_days` (INTEGER): Delivery duration in whole days (range 1 to 13, mean 4.80).
- `is_late` (INTEGER): Binary late flag: `1` if `order_delivered_customer_date > order_estimated_delivery_date` (4,087 orders), `0` if on time (15,913 orders).

Table `customers` (8,000 rows; 1 row per customer)
- `customer_id` (TEXT): Unique customer identifier (e.g., `CUST100000`). Links 1-to-many to `orders.customer_id`.
- `customer_unique_id` (TEXT): Persistent customer ID (e.g., `UNIQ200000`). In this dataset `customer_id` and `customer_unique_id` are strictly 1-to-1 (8,000 unique each); repeat buyers reuse `customer_id` across orders.
- `customer_zip_code_prefix` (INTEGER): 5-digit customer postal prefix.
- `customer_city` (TEXT): Customer city (12 cities total).
- `customer_state` (TEXT): 2-letter Indian state/UT code (10 states total).

Table `order_items` (40,001 rows; 1 row per line item in an order, 1-3 items per order)
- `order_id` (TEXT): Foreign key referencing `orders.order_id`.
- `order_item_id` (INTEGER): Line-item sequence number within the order (`1`, `2`, or `3`).
- `product_id` (TEXT): Foreign key referencing `products.product_id`.
- `seller_id` (TEXT): Foreign key referencing `sellers.seller_id`.
- `shipping_limit_date` (TEXT): Seller shipping deadline (`2023-01-03 03:00:00` to `2024-12-08 08:00:00`).
- `price` (REAL): Item unit price (range 199.21 to 2998.99, mean 1603.38).
- `freight_value` (REAL): Item shipping/freight charge (range 30.00 to 150.00, mean 90.12).

Table `order_payments` (22,024 rows; 1-2 payment rows per order)
- `order_id` (TEXT): Foreign key referencing `orders.order_id`.
- `payment_sequential` (INTEGER): Payment sequence for split payments (`1` for all 20,000 orders; `2` for 2,024 split-payment orders).
- `payment_type` (TEXT): Payment method (exact case-sensitive values): `'UPI'` (3,796), `'credit_card'` (3,745), `'net_banking'` (3,679), `'debit_card'` (3,656), `'wallet'` (3,587), `'COD'` (3,561).
- `payment_installments` (INTEGER): Number of EMI/installments (integers 1 to 12).
- `payment_value` (REAL): Payment amount for this payment row (range 199.08 to 3999.98, mean 2100.84).

Table `order_reviews` (19,042 rows; 1 review per delivered order)
- `review_id` (TEXT): Unique review identifier (e.g., `REV600000`).
- `order_id` (TEXT): Foreign key referencing `orders.order_id` (only `'delivered'` orders have reviews).
- `review_score` (INTEGER): Customer rating from 1 to 5 (`1`: 2,350, `2`: 2,688, `3`: 2,738, `4`: 5,037, `5`: 6,229).
- `review_comment_title` (TEXT): Sentiment title bucket: `'Good'` (11,266; scores 4-5), `'Average'` (2,738; score 3), `'Bad'` (5,038; scores 1-2).
- `review_comment_message` (TEXT): Review text in English or Hinglish (25 distinct review templates).
- `review_creation_date` (TEXT): When the review was submitted (`2023-01-03 03:00:00` to `2024-12-17 00:00:00`).
- `review_answer_timestamp` (TEXT): When the review response was recorded (`2023-01-05 03:00:00` to `2024-12-17 00:00:00`).

Table `products` (3,000 rows; 1 row per product)
- `product_id` (TEXT): Unique product identifier (e.g., `PROD400000`).
- `product_category_name` (TEXT): Category key (20 categories; joins to `category_translation.product_category_name`).
- `product_name_lenght` (INTEGER): Character length of product title (note spelling `lenght`; range 20 to 60).
- `product_description_lenght` (INTEGER): Character length of description (note spelling `lenght`; range 100 to 800).
- `product_photos_qty` (INTEGER): Number of product photos (range 1 to 8).
- `product_weight_g` (INTEGER): Product weight in grams (range 100 to 3000).
- `product_length_cm` (INTEGER): Package length in cm (range 10 to 50).
- `product_height_cm` (INTEGER): Package height in cm (range 5 to 40).
- `product_width_cm` (INTEGER): Package width in cm (range 10 to 40).

Table `sellers` (1,000 rows; 1 row per seller)
- `seller_id` (TEXT): Unique seller identifier (e.g., `SELL300000`).
- `seller_zip_code_prefix` (INTEGER): 5-digit seller postal prefix.
- `seller_city` (TEXT): Seller city (same 12 Indian cities).
- `seller_state` (TEXT): 2-letter Indian state/UT code (same 10 states).

Table `geolocation` (1,200 rows; 100 rows per city, 1,190 unique zip prefixes)
- `geolocation_zip_code_prefix` (INTEGER): 5-digit postal prefix (has 10 duplicate prefixes; aggregate before joining).
- `geolocation_lat` (REAL): Latitude (10.5339 to 29.1833).
- `geolocation_lng` (REAL): Longitude (72.0778 to 88.8546).
- `geolocation_city` (TEXT): City name (12 cities, 100 rows each).
- `geolocation_state` (TEXT): 2-letter state/UT code (10 states).

Table `category_translation` (20 rows; 1 row per category)
- `product_category_name` (TEXT): Category name matching `products.product_category_name`.
- `product_category_name_english` (TEXT): English category name (1-to-1 match with `product_category_name` in this dataset).

3. Exact Join Keys & Important Join Rules
----------------------------------------
- `orders.customer_id = customers.customer_id` (many-to-1)
- `order_items.order_id = orders.order_id` (many-to-1; 1-3 items per order)
- `order_items.product_id = products.product_id` (many-to-1)
- `order_items.seller_id = sellers.seller_id` (many-to-1)
- `order_payments.order_id = orders.order_id` (many-to-1; 1-2 payment rows per order)
- `order_reviews.order_id = orders.order_id` (1-to-1 for delivered orders; 0 rows for non-delivered orders)
- `products.product_category_name = category_translation.product_category_name` (many-to-1)
- `customers.customer_zip_code_prefix = geolocation.geolocation_zip_code_prefix` / `sellers.seller_zip_code_prefix = geolocation.geolocation_zip_code_prefix` (sparse: only ~1.7% of customer/seller zip prefixes appear in `geolocation`, and `geolocation` has duplicate zip prefixes. Prefer `customers.customer_city`/`customer_state` or `sellers.seller_city`/`seller_state` directly, or aggregate `geolocation` by `geolocation_city` or `geolocation_zip_code_prefix` before joining).

CRITICAL AGGREGATION WARNING:
- Never join `order_items` directly with `order_payments` in the same `SUM(...)` query! Because an order can have up to 3 items AND up to 2 payments, joining them directly multiplies rows and inflates both `price` and `payment_value`. Pre-aggregate one or both tables by `order_id` in a CTE first.
- Use `order_items` (`SUM(price)` or `SUM(price + freight_value)`) for product, category, or seller revenue. Use `order_payments` (`SUM(payment_value)`) for payment-method and gross payment analysis (`order_items` totals and `order_payments` totals are independent in this dataset).

4. Key Distinct Values
----------------------
- `order_status`: `'delivered'` (19,042), `'shipped'` (492), `'canceled'` (466).
- `payment_type` (case-sensitive): `'UPI'`, `'credit_card'`, `'net_banking'`, `'debit_card'`, `'wallet'`, `'COD'`.
- `review_score` & `review_comment_title`: `1` (`'Bad'`), `2` (`'Bad'`), `3` (`'Average'`), `4` (`'Good'`), `5` (`'Good'`).
- Cities & States (12 cities across 10 states):
  - `MH`: Mumbai (686 customers / 80 sellers), Pune (682 / 79)
  - `TN`: Coimbatore (690 / 84), Chennai (648 / 83)
  - `MP`: Indore (711 / 91)
  - `TS`: Hyderabad (699 / 84)
  - `RJ`: Jaipur (690 / 79)
  - `GJ`: Ahmedabad (655 / 80)
  - `DL`: Delhi (649 / 97)
  - `WB`: Kolkata (645 / 87)
  - `UP`: Lucknow (624 / 71)
  - `KA`: Bangalore (621 / 85)
  Top customer states: `MH` (1,368), `TN` (1,338), `MP` (711), `TS` (699), `RJ` (690).
  Top customer cities: Indore (711), Hyderabad (699), Coimbatore (690), Jaipur (690), Mumbai (686).
- Product Categories (all 20 in `products.product_category_name`):
  `handbags` (167), `mens_shirt` (163), `electronics_accessories` (161), `kitchen_storage` (157), `grocery` (156), `kurta` (155), `toys` (154), `saree` (154), `watches` (151), `lehenga` (151), `footwear` (150), `beauty` (150), `home_decor` (150), `bedsheets` (149), `sunglasses` (145), `kids_wear` (143), `jewellery` (142), `mens_tshirt` (139), `mobile_cover` (137), `jeans` (126).

5. SQLite Query Guidelines
--------------------------
- Write read-only SQLite `SELECT` (or `WITH ... SELECT`) queries only.
- Use exact column names (e.g., `product_name_lenght`, `product_description_lenght`).
- Use exact string literals for `payment_type` (`'UPI'`, `'COD'`, `'credit_card'`, etc.) and `order_status` (`'delivered'`, `'shipped'`, `'canceled'`).
- For monthly trends, use `strftime('%Y-%m', order_purchase_timestamp) AS month`.
""".strip()


_TABLE_HEADER_RE = re.compile(r"^Table\s+`([a-zA-Z0-9_]+)`\s+\(([^)]+)\)$")
_COLUMN_LINE_RE = re.compile(r"^-\s+`([a-zA-Z0-9_]+)`\s+\(([A-Z]+)\):\s+(.+)$")


class ColumnDoc(TypedDict):
    """Documented metadata for a single column."""

    name: str
    type: str
    description: str


class TableDoc(TypedDict):
    """Documented metadata for a single database table."""

    name: str
    description: str
    columns: dict[str, ColumnDoc]


def get_schema_context() -> str:
    """Return the plain-English schema guide for LLM SQL generation."""
    return SCHEMA_CONTEXT


def get_schema_descriptions() -> dict[str, TableDoc]:
    """Parse table and column descriptions from `SCHEMA_CONTEXT` in canonical order."""
    tables: dict[str, TableDoc] = {}
    current_table: TableDoc | None = None

    for raw_line in SCHEMA_CONTEXT.splitlines():
        line = raw_line.strip()
        table_match = _TABLE_HEADER_RE.match(line)
        if table_match:
            table_name, summary = table_match.groups()
            description = summary.split("; ", 1)[1] if "; " in summary else summary
            current_table = {
                "name": table_name,
                "description": description,
                "columns": {},
            }
            tables[table_name] = current_table
            continue

        if current_table is not None:
            col_match = _COLUMN_LINE_RE.match(line)
            if col_match:
                col_name, col_type, col_desc = col_match.groups()
                current_table["columns"][col_name] = {
                    "name": col_name,
                    "type": col_type,
                    "description": col_desc,
                }
            elif line and not line.startswith("-"):
                current_table = None

    return tables
