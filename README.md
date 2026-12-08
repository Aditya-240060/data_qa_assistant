# Data Question Answerer (Indian E-Commerce SQLite + Gemini)

A full-stack natural-language analytics assistant that translates plain-English business questions into validated, read-only SQLite queries over a 9-table, 114,287-row Indian e-commerce dataset, verifies and executes the SQL safely, explains results strictly from observed rows, and auto-renders interactive Plotly visualizations.

![Data QA Assistant UI](docs/ui_demo.png)

---

## Table of Contents

- [Architecture & Request Flow](#architecture--request-flow)
- [Key Engineering Features](#key-engineering-features)
- [Database Schema](#database-schema)
- [Setup & Run Commands](#setup--run-commands)
- [35-Question Evaluation Benchmark](#35-question-evaluation-benchmark)
- [Project Structure](#project-structure)

---

## Architecture & Request Flow

```mermaid
flowchart TD
    UI["Streamlit UI (ui/app.py)"] -->|"GET /schema, POST /ask"| API["FastAPI Backend (app/main.py)"]
    API -->|"answer_question()"| Grounding["Schema Grounding (app/schema.py) + Gemini SQLPlan"]
    Grounding -->|"can_answer = false"| Unanswerable["Return status = UNANSWERABLE (skips SQLite)"]
    Grounding -->|"can_answer = true"| Guard["sqlglot AST Guard & LIMIT Cap (app/sql_guard.py)"]
    Guard -->|"UnsafeSQLError"| Retry["Self-Correcting SQL Retry Loop (up to 3 SQL attempts)"]
    Guard -->|"Sanitized SELECT / CTE"| DB["3-Layer Read-Only SQLite (app/db.py -> data/ecommerce.db)"]
    DB -->|"sqlite3.Error"| Retry
    Retry --> Guard
    DB -->|"columns, rows, truncated"| Explain["Gemini Grounded Summary (or 503/429/timeout fallback)"]
    Explain -->|"QAResult JSON"| API
    API -->|"DataFrame + CSV + Plotly Auto-Chart"| UI
```

1. **Streamlit Frontend (`ui/app.py`)** loads the live schema from `GET /schema`, displays 6 clickable sample questions (joins, aggregations, monthly trends, and an unanswerable trap), and submits user questions to `POST /ask` on `http://127.0.0.1:8000`.
2. **FastAPI Backend (`app/main.py`)** validates payloads (`AskRequest`: non-blank `question`, `1 <= max_rows <= 10000`), routes requests to `app.qa_agent.answer_question()`, and maps validation/config/upstream errors cleanly to HTTP `400`/`422`/`502`/`503`/`500` status codes.
3. **Schema Grounding + SQL Planning (`app/schema.py`, `app/qa_agent.py`)** sends `SCHEMA_CONTEXT` (tables, exact enum values, join keys, date spans, and anti-fan-out CTE rules) to Gemini with `response_schema=SQLPlan` (`temperature=0.0`). Out-of-scope questions short-circuit with `status="UNANSWERABLE"`.
4. **SQL AST Guard (`app/sql_guard.py`)** parses generated SQL in SQLite dialect via `sqlglot`, rejects multi-statement or non-`SELECT` queries and unsafe AST nodes, and enforces `LIMIT <= max_rows`.
5. **Read-Only Execution (`app/db.py`)** runs the sanitized SQLite query against `data/ecommerce.db` with `mode=ro`, `PRAGMA query_only = ON;`, and an authorizer hook, returning `columns`, `rows`, and `truncated`.
6. **Grounded Explanation & Auto-Chart (`app/qa_agent.py`, `ui/app.py`)** summarizes only the returned JSON rows (`temperature=0.1`) and renders a status badge, SQL attempt count, expandable SQL block, `pandas.DataFrame` with CSV export, truncation warnings, and an interactive `plotly.express` bar or line chart when eligible.

---

## Key Engineering Features

- **3-Layer Read-Only Database Lock (`app/db.py`)**:
  1. Opens SQLite via URI `?mode=ro`.
  2. Executes `PRAGMA query_only = ON;` immediately upon connection.
  3. Attaches `conn.set_authorizer(_readonly_authorizer)` to deny `SQLITE_ATTACH`, `SQLITE_DETACH`, and any mutating/argumented `PRAGMA` statements (allowing only argumentless read-only inspection pragmas). Queries fetch `max_rows + 1` rows to detect truncation accurately.
- **`sqlglot` AST Validation & Row Caps (`app/sql_guard.py`)**:
  - Enforces a single non-empty statement whose top-level AST is `Select` or `SetOperation` (supporting CTEs and `UNION`s).
  - Walks every AST node to reject `Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Command`, `Pragma`, `Attach`, `Detach`, `Merge`, `TruncateTable`, `LoadData`, `Set`, `Transaction`, `Commit`, `Rollback`, `Into`, `Kill`, `Use`, and `Analyze` (blocking writable CTEs and injection attempts).
  - Strips markdown code fences and caps or injects a top-level `LIMIT <= max_rows` (default `100`).
- **Unanswerable Question Routing (`app/qa_agent.py`)**:
  - Structured planning (`SQLPlan(can_answer, reason, sql)`) rejects questions asking for fields or concepts absent from the database (e.g., weather, inventory levels, customer PII, future predictions, wholesale profit margins) before any SQLite execution occurs.
- **Self-Correcting SQL Retry Loop (`app/qa_agent.py`)**:
  - Retries SQL generation up to `max_retries=2` times (3 total attempts) whenever `sanitize_sql()` or `run_readonly_query()` raises `UnsafeSQLError` or `sqlite3.Error`, passing both the failed SQL and exact error back to Gemini.
- **Transient Resilience & 503/429 Graceful Degradation (`app/qa_agent.py`)**:
  - Configures `google.genai.types.HttpOptions(timeout=30_000, retry_options=HttpRetryOptions(attempts=1))` to prevent hidden SDK retry multiplication and enforce a 30-second HTTP timeout.
  - Retries `429 RESOURCE_EXHAUSTED` and `503 UNAVAILABLE` up to `_MAX_TRANSIENT_ATTEMPTS = 3` (`1s` → `2s` exponential backoff), automatically fails over bidirectionally between `gemini-3.5-flash` and `gemini-3.5-flash-lite` (immediately on timeouts), and degrades gracefully during the explanation step: if SQL execution already succeeded and only the explanation LLM call fails with a transient or timeout error, `status` remains `"ANSWERED"` with a deterministic row-grounded fallback explanation (`_build_fallback_explanation`).
- **Auto-Chart Engine (`ui/app.py`)**:
  - Automatically renders an interactive `plotly.express` bar chart (categorical x-axis) or chronologically sorted line chart (ISO date/month x-axis) whenever `status == "ANSWERED"`, the result contains `2–30` rows, `1` categorical/date column, and at least `1` numeric column (with an interactive metric selector when multiple numeric columns are present).

---

## Database Schema

Loaded by `scripts/load_db.py` from the 9 raw CSVs in `data/raw/` into `data/ecommerce.db` (114,287 total rows across 2023-01-01 to 2024-12-17, with join indexes built on all key columns):

| Table | Rows | Description |
| --- | ---: | --- |
| `orders` | 20,000 | Order lifecycle timestamps, `order_status`, `delivery_time_days`, `is_late` |
| `customers` | 8,000 | Customer IDs, postal prefixes, 12 cities across 10 Indian states |
| `order_items` | 40,001 | Line items (1–3 per order) linking `orders`, `products`, `sellers`, `price`, `freight_value` |
| `order_payments` | 22,024 | Payment methods (`UPI`, `credit_card`, `debit_card`, `net_banking`, `wallet`, `COD`), installments, split sequences |
| `order_reviews` | 19,042 | Customer ratings (1–5), sentiment titles, English/Hinglish review messages for delivered orders |
| `products` | 3,000 | Product categories, dimensions, weight, photo counts |
| `sellers` | 1,000 | Seller locations across 12 cities and 10 states |
| `geolocation` | 1,200 | Postal prefix latitude/longitude coordinates |
| `category_translation` | 20 | Product category name to English lookup |

---

## Setup & Run Commands

### 1. Environment & Dependencies

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root with your Gemini API key (and optional default model override):

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional: GEMINI_MODEL=gemini-3.5-flash
```

### 2. Build the SQLite Database

```bash
python scripts/load_db.py
```

### 3. Run the FastAPI Backend & Streamlit UI

Start the API server in terminal 1:

```bash
uvicorn app.main:app --reload
```

Start the Streamlit UI in terminal 2:

```bash
streamlit run ui/app.py
```

Optional CLI usage (no UI required):

```bash
python -m app.qa_agent "What is the total payment value by payment type?"
```

### 4. Run the Offline Unit Test Suite

All 52 unit tests run offline (Gemini API calls are mocked) across `tests/test_db.py`, `tests/test_qa_agent.py`, `tests/test_api.py`, and `tests/test_evaluate.py`:

```bash
python -m unittest discover -s tests -v
```

### 5. Run the 35-Question Evaluation Benchmark

```bash
# Full 35-question benchmark (writes eval_results.json)
python evaluate.py

# Quick smoke check on first 5 questions, skipping narrative explanation calls
python evaluate.py --limit 5 --skip-explanation

# Specify a model explicitly
python evaluate.py --model gemini-3.5-flash-lite
```

---

## 35-Question Evaluation Benchmark

Results below are from the latest full run in [`eval_results.json`](eval_results.json) against `data/eval_questions.json` (`model = gemini-3.5-flash-lite`, `skip_explanation = false`):

| Metric | Value |
| --- | --- |
| **Model** | `gemini-3.5-flash-lite` |
| **Questions Evaluated** | `35` |
| **Overall Accuracy** | **29 / 35 (82.9%)** |
| **SQL Retry Rate** | **0 / 35 (0.0%)** |
| **Average Latency** | **14.22s** |

### Per-Category Accuracy

| Category | Passed | Total | Accuracy |
| --- | ---: | ---: | ---: |
| `aggregations_and_totals` | 6 | 7 | 85.7% |
| `date_status_value_filters` | 6 | 7 | 85.7% |
| `multi_table_joins` | 7 | 10 | 70.0% |
| `top_n_and_grouped` | 5 | 6 | 83.3% |
| `unanswerable_traps` | 5 | 5 | 100.0% |

### Observed Failure Modes

- **Zero SQL syntax or logic failures**: Every question that completed SQL planning (`33 / 33`) generated valid, schema-accurate SQL on the first attempt (`0.0%` retry rate), including CTE anti-fan-out joins and `5 / 5` (`100.0%`) rejection on `unanswerable_traps`.
- **All 6 failures were API `504 DEADLINE_EXCEEDED` timeouts**:
  - `q07` and `q23` encountered `ServerError: 504 DEADLINE_EXCEEDED` during initial SQL planning (`attempts=0`).
  - `q12`, `q16`, `q20`, and `q28` generated accurate SQL on attempt 1 whose `actual_rows` matched `expected_rows`, and only marked `FAILED` because `504 DEADLINE_EXCEEDED` occurred on the second narrative explanation LLM call (`_TRANSIENT_STATUS_CODES` currently intercepts `429` and `503` rather than `504`). Running with `--skip-explanation` or adding `504` to `_TRANSIENT_STATUS_CODES` resolves this class of explanation-stage misses.

---

## Project Structure

```text
data_qa_assistant/
├── app/
│   ├── __init__.py
│   ├── db.py                 # 3-layer read-only SQLite execution & row truncation check
│   ├── main.py               # FastAPI service (/health, /schema, /ask)
│   ├── qa_agent.py           # Gemini SQL planning, retry loop, fallback, & CLI
│   ├── schema.py             # Grounded plain-English schema context & metadata parser
│   └── sql_guard.py          # sqlglot AST validator & LIMIT cap enforcement
├── data/
│   ├── ecommerce.db          # Generated SQLite database (9 tables, 114,287 rows)
│   ├── eval_questions.json   # 35 curated benchmark questions + verified ground_truth_sql
│   └── raw/                  # 9 source CSV datasets
├── docs/
│   └── ui_demo.png           # Streamlit UI screenshot
├── scripts/
│   └── load_db.py            # Idempotent CSV -> SQLite loader & index builder
├── tests/
│   ├── test_api.py           # FastAPI TestClient, Auto-Chart, & Streamlit AppTest tests
│   ├── test_db.py            # Read-only DB lock, joins, indexes, & loader tests
│   ├── test_evaluate.py      # Benchmark dataset, SQL execution, & comparator tests
│   └── test_qa_agent.py      # sqlglot guard, retry, fallback, & degradation tests
├── ui/
│   └── app.py                # Streamlit UI, live schema explorer, CSV export, Plotly charts
├── evaluate.py               # CLI benchmark runner & Markdown/JSON reporter
├── eval_results.json         # Recorded 35-question benchmark output
├── requirements.txt          # Python dependencies
└── README.md
```
