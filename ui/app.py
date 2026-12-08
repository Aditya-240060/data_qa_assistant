"""Streamlit frontend for the Data Question Answerer."""

from __future__ import annotations

import os
import re
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API_BASE_URL = os.getenv("QA_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT_SECONDS = 90
SCHEMA_TIMEOUT_SECONDS = 5

SAMPLE_QUESTIONS: list[tuple[str, str]] = [
    (
        "Aggregation",
        "What is the total payment value and transaction count by payment type?",
    ),
    (
        "Multi-table Join",
        "Which top 10 product categories generate the highest total item revenue?",
    ),
    (
        "Monthly Trend",
        "What is the monthly order count and total revenue trend across 2023 and 2024?",
    ),
    (
        "City & Review Join",
        "How do average review scores and late delivery rates compare across the 12 customer cities?",
    ),
    (
        "State Logistics Join",
        "Which 10 customer states have the highest total freight charges and average delivery time in days?",
    ),
    (
        "Unanswerable Trap",
        "What was the weather forecast and warehouse inventory level in Mumbai during December 2024?",
    ),
]

_STATUS_BADGE_COLORS: dict[str, str] = {
    "ANSWERED": "green",
    "UNANSWERABLE": "orange",
    "FAILED": "red",
}

_DATE_NAME_RE = re.compile(
    r"(?:^|_)(?:date|month|year|week|day|quarter|time|timestamp|period|ym)(?:$|_)",
    re.IGNORECASE,
)
_DATE_VALUE_RE = re.compile(
    r"^\d{4}(?:-(?:0[1-9]|1[0-2])(?:-(?:0[1-9]|[12]\d|3[01])(?:[ T]\d{2}:\d{2}(?::\d{2})?)?)?|-Q[1-4]|-W\d{2})$"
)


def _format_label(col_name: str) -> str:
    """Turn snake_case column names into clean axis/title labels."""
    return col_name.replace("_", " ").strip().title()


def _is_numeric_series(series: pd.Series) -> bool:
    """Return True when a Series holds numeric values (excluding booleans)."""
    if pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_numeric_dtype(series):
        return series.notna().any()
    non_null = series.dropna()
    if non_null.empty:
        return False
    return all(
        isinstance(val, (int, float)) and not isinstance(val, bool)
        for val in non_null
    )


def _is_date_series(series: pd.Series, col_name: str) -> bool:
    """Return True when a non-numeric column represents dates or time periods."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    non_null = series.dropna()
    if non_null.empty:
        return False

    str_vals = non_null.astype(str).str.strip()
    iso_ratio = float(str_vals.str.match(_DATE_VALUE_RE).mean())
    if iso_ratio >= 0.8:
        return True

    if _DATE_NAME_RE.search(col_name):
        parsed = pd.to_datetime(str_vals, errors="coerce", format="mixed")
        if float(parsed.notna().mean()) >= 0.8:
            return True

    return False


def _date_sort_key(value: Any) -> pd.Timestamp:
    """Normalize supported date labels for chronological sorting."""
    label = str(value).strip()
    quarter_match = re.fullmatch(r"(\d{4})-Q([1-4])", label)
    if quarter_match:
        year, quarter = map(int, quarter_match.groups())
        return pd.Timestamp(year=year, month=(quarter - 1) * 3 + 1, day=1)

    week_match = re.fullmatch(r"(\d{4})-W(\d{2})", label)
    if week_match:
        year, week = map(int, week_match.groups())
        return pd.to_datetime(
            f"{year}-W{week:02d}-1",
            format="%G-W%V-%u",
            errors="coerce",
        )

    return pd.to_datetime(label, format="mixed", errors="coerce")


def get_chart_spec(
    df: pd.DataFrame,
    status: str,
) -> Optional[dict[str, Any]]:
    """Determine whether a query result qualifies for Auto-Chart and return its spec.

    Qualifies when:
    - status == "ANSWERED"
    - 2 <= len(df) <= 30
    - Exactly 1 categorical/date column and at least 1 numeric column
    """
    if status != "ANSWERED" or df.empty or not (2 <= len(df) <= 30):
        return None
    if df.columns.has_duplicates:
        return None

    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in df.columns:
        series = df[col]
        if _is_numeric_series(series):
            numeric_cols.append(str(col))
        else:
            categorical_cols.append(str(col))

    if len(categorical_cols) != 1 or len(numeric_cols) < 1:
        return None

    x_col = categorical_cols[0]
    chart_type = "line" if _is_date_series(df[x_col], x_col) else "bar"
    return {
        "chart_type": chart_type,
        "x_col": x_col,
        "numeric_cols": numeric_cols,
    }


def build_auto_chart(
    df: pd.DataFrame,
    status: str,
    metric_col: Optional[str] = None,
) -> Optional[go.Figure]:
    """Build a Plotly Express bar or line chart when Auto-Chart conditions are met."""
    spec = get_chart_spec(df, status)
    if spec is None:
        return None

    x_col: str = spec["x_col"]
    numeric_cols: list[str] = spec["numeric_cols"]
    y_col = metric_col if metric_col in numeric_cols else numeric_cols[0]
    chart_type: str = spec["chart_type"]

    chart_df = df.copy()
    for num_col in numeric_cols:
        chart_df[num_col] = pd.to_numeric(chart_df[num_col], errors="coerce")

    x_label = _format_label(x_col)
    y_label = _format_label(y_col)
    labels = {col: _format_label(col) for col in [x_col, *numeric_cols]}

    if chart_type == "line":
        sort_col = "__chart_date_sort_key__"
        while sort_col in chart_df.columns:
            sort_col += "_"
        chart_df[sort_col] = chart_df[x_col].map(_date_sort_key)
        chart_df = chart_df.sort_values(sort_col, kind="stable").drop(columns=sort_col)
        fig = px.line(
            chart_df,
            x=x_col,
            y=y_col,
            markers=True,
            hover_data=numeric_cols,
            title=f"{y_label} Over {x_label}",
            labels=labels,
        )
        fig.update_layout(
            hovermode="x unified",
            margin=dict(l=20, r=20, t=48, b=20),
        )
    else:
        fig = px.bar(
            chart_df,
            x=x_col,
            y=y_col,
            hover_data=numeric_cols,
            title=f"{y_label} by {x_label}",
            labels=labels,
        )
        fig.update_layout(
            hovermode="closest",
            margin=dict(l=20, r=20, t=48, b=20),
        )

    return fig


def fetch_health(api_base_url: str = API_BASE_URL) -> bool:
    """Return True if the FastAPI backend /health endpoint responds with ok."""
    try:
        resp = requests.get(f"{api_base_url}/health", timeout=SCHEMA_TIMEOUT_SECONDS)
        return resp.status_code == 200 and resp.json().get("status") == "ok"
    except requests.RequestException:
        return False


@st.cache_data(ttl=60, show_spinner=False)
def fetch_schema(api_base_url: str = API_BASE_URL) -> dict[str, Any]:
    """Load the live database schema from GET /schema."""
    resp = requests.get(f"{api_base_url}/schema", timeout=SCHEMA_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return resp.json()


def ask_backend(
    question: str,
    max_rows: int = 100,
    api_base_url: str = API_BASE_URL,
) -> dict[str, Any]:
    """Send a question to POST /ask and return a QAResult-shaped dictionary."""
    try:
        resp = requests.post(
            f"{api_base_url}/ask",
            json={"question": question, "max_rows": max_rows},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        return {
            "question": question,
            "status": "FAILED",
            "sql": None,
            "columns": [],
            "rows": [],
            "truncated": False,
            "attempts": 0,
            "explanation": "",
            "error": (
                f"Could not connect to FastAPI backend at {api_base_url}. "
                f"Start it with `uvicorn app.main:app --reload`. Details: {exc}"
            ),
        }

    if resp.status_code == 200:
        return resp.json()

    detail: str
    try:
        payload = resp.json()
        detail = str(payload.get("detail") or payload)
    except ValueError:
        detail = resp.text or f"HTTP {resp.status_code}"

    return {
        "question": question,
        "status": "FAILED",
        "sql": None,
        "columns": [],
        "rows": [],
        "truncated": False,
        "attempts": 0,
        "explanation": "",
        "error": f"API error ({resp.status_code}): {detail}",
    }


def _queue_sample_question(question: str) -> None:
    """Queue a clicked sample question for execution in the main view."""
    st.session_state["pending_question"] = question


def render_sidebar() -> int:
    """Render sidebar connection status, schema explorer, and sample questions."""
    with st.sidebar:
        st.title("E-Commerce QA")

        api_healthy = fetch_health()
        if api_healthy:
            st.success(f"API connected (`{API_BASE_URL}`)")
        else:
            st.error(
                f"API offline at `{API_BASE_URL}`.\n\n"
                "Run: `uvicorn app.main:app --reload`"
            )

        max_rows = int(
            st.number_input(
                "Max rows per query",
                min_value=1,
                max_value=1000,
                value=100,
                step=10,
                help="Caps SQLite rows returned by POST /ask.",
            )
        )

        st.divider()
        st.subheader("Database Schema")
        with st.expander("Database Schema Explorer", expanded=False):
            try:
                schema = fetch_schema()
                tables = schema.get("tables", [])
                st.caption(
                    f"{schema.get('total_tables', len(tables))} tables · "
                    f"{schema.get('total_rows', 0):,} total rows"
                )
                table_names = [t["name"] for t in tables]
                selected = st.selectbox(
                    "Table",
                    options=["All tables", *table_names],
                    index=0,
                    key="schema_table_filter",
                )
                visible_tables = (
                    tables
                    if selected == "All tables"
                    else [t for t in tables if t["name"] == selected]
                )
                for table in visible_tables:
                    st.markdown(
                        f"**`{table['name']}`** ({table.get('row_count', 0):,} rows)"
                    )
                    if table.get("description"):
                        st.caption(table["description"])
                    col_lines = [
                        f"- `{col['name']}` (`{col['type']}`): {col.get('description', '')}"
                        for col in table.get("columns", [])
                    ]
                    if col_lines:
                        st.markdown("\n".join(col_lines))
                    st.markdown("---")
            except requests.RequestException as exc:
                st.warning(f"Unable to load live schema: {exc}")
                if st.button("Retry schema load", key="retry_schema_btn"):
                    fetch_schema.clear()
                    st.rerun()

        st.divider()
        st.subheader("Sample Questions")
        st.caption("Click any question to run it immediately:")
        for idx, (category, sample_q) in enumerate(SAMPLE_QUESTIONS):
            st.button(
                f"**{category}** — {sample_q}",
                key=f"sample_question_{idx}",
                width="stretch",
                on_click=_queue_sample_question,
                args=(sample_q,),
            )

        if st.session_state.get("history"):
            st.divider()
            if st.button("Clear Query History", key="clear_history_btn", width="stretch"):
                st.session_state["history"] = []
                st.rerun()

    return max_rows


def render_qa_response(result: dict[str, Any], item_index: int) -> None:
    """Render one QAResult card (badges, explanation, SQL, table, CSV, Auto-Chart)."""
    status = str(result.get("status") or "FAILED")
    attempts = int(result.get("attempts") or 0)
    badge_color = _STATUS_BADGE_COLORS.get(status, "gray")

    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(status, color=badge_color)
        st.badge(f"SQL Attempts: {attempts}", color="gray")

    explanation = (result.get("explanation") or "").strip()
    error = result.get("error")

    if explanation:
        st.markdown(explanation)

    if status == "FAILED" and error:
        st.error(error)
    elif not explanation and status == "UNANSWERABLE":
        st.info("This question cannot be answered from the available database schema.")

    sql = result.get("sql")
    if sql:
        with st.expander("Generated SQL", expanded=False):
            st.code(sql, language="sql")

    columns = result.get("columns") or []
    rows = result.get("rows") or []

    if columns:
        df = pd.DataFrame(rows, columns=columns)

        if result.get("truncated"):
            st.warning(
                f"Results truncated to {len(df):,} rows by the row limit. "
                "Increase 'Max rows per query' in the sidebar or narrow your question."
            )

        if df.empty:
            st.info("Query succeeded and returned 0 matching rows.")
        else:
            st.dataframe(df, width="stretch", hide_index=True)

            csv_data = df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download CSV",
                data=csv_data,
                file_name=f"qa_result_{item_index + 1}.csv",
                mime="text/csv",
                key=f"download_csv_{item_index}",
            )

            chart_spec = get_chart_spec(df, status)
            if chart_spec is not None:
                numeric_cols: list[str] = chart_spec["numeric_cols"]
                selected_metric = numeric_cols[0]
                if len(numeric_cols) > 1:
                    selected_metric = st.selectbox(
                        "Chart metric",
                        options=numeric_cols,
                        index=0,
                        key=f"chart_metric_{item_index}",
                    )
                fig = build_auto_chart(df, status, metric_col=selected_metric)
                if fig is not None:
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        key=f"auto_chart_{item_index}",
                    )


def main() -> None:
    """Entry point for the Streamlit Data Question Answerer app."""
    st.set_page_config(
        page_title="Data Question Answerer",
        page_icon="📊",
        layout="wide",
    )

    st.session_state.setdefault("history", [])
    max_rows = render_sidebar()

    st.title("Indian E-Commerce Data Question Answerer")
    st.caption(
        "Ask natural-language analytical questions over the 9-table SQLite database "
        "(`orders`, `customers`, `order_items`, `order_payments`, `order_reviews`, "
        "`products`, `sellers`, `geolocation`, `category_translation`)."
    )

    for idx, entry in enumerate(st.session_state["history"]):
        with st.chat_message("user"):
            st.markdown(entry["question"])
        with st.chat_message("assistant"):
            render_qa_response(entry["result"], item_index=idx)

    typed_question = st.chat_input(
        "Ask a question about orders, revenue, categories, payments, or deliveries..."
    )
    queued_question = st.session_state.pop("pending_question", None)
    active_question = (typed_question or queued_question or "").strip()

    if active_question:
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.spinner("Generating SQL and querying database..."):
                result = ask_backend(active_question, max_rows=max_rows)
            new_index = len(st.session_state["history"])
            st.session_state["history"].append(
                {"question": active_question, "result": result}
            )
            render_qa_response(result, item_index=new_index)


if __name__ == "__main__":
    main()
