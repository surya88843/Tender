# app.py
from __future__ import annotations

import io
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st
from openpyxl.utils import get_column_letter
from pypdf import PdfReader
from rapidfuzz import fuzz


@dataclass(frozen=True)
class AppConfig:
    page_title: str = "Tender AI"
    layout: str = "wide"
    upload_dir: str = "uploads"
    report_dir: str = "reports"
    products_csv: str = "products.csv"
    tenders_csv: str = "tenders.csv"
    history_csv: str = "tender_history.csv"
    max_pdf_pages: int = 20
    max_upload_size_mb: int = 25
    exact_match_threshold: float = 85.0
    partial_match_threshold: float = 65.0


CONFIG = AppConfig()

PRODUCTS_REQUIRED_COLUMNS = {
    "product_name",
    "spec_name",
    "spec_value",
    "importance",
    "keywords",
}
TENDERS_REQUIRED_COLUMNS = {
    "product_hint",
}
HISTORY_REQUIRED_COLUMNS = {
    "tender_name",
    "product",
    "match_score",
    "risk",
    "recommendation",
    "created_at",
}

VALID_IMPORTANCE = {"High", "Medium", "Low"}


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )


def ensure_directories() -> None:
    Path(CONFIG.upload_dir).mkdir(parents=True, exist_ok=True)
    Path(CONFIG.report_dir).mkdir(parents=True, exist_ok=True)


def sanitize_filename(filename: str) -> str:
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    return name[:200] or "uploaded.pdf"


def sanitize_slug(value: str) -> str:
    value = value.strip()
    value = re.sub(r"[^\w.-]+", "_", value)
    return value[:120] or "report"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def clean_text(text: str) -> str:
    normalized = str(text).lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


def normalize_dataframe_strings(df: pd.DataFrame) -> pd.DataFrame:
    copy_df = df.copy()
    for col in copy_df.columns:
        if pd.api.types.is_object_dtype(copy_df[col]):
            copy_df[col] = copy_df[col].fillna("").astype(str).str.strip()
    return copy_df


def validate_required_columns(df: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {', '.join(sorted(missing))}")


def load_csv_checked(path: str, required_columns: set[str], label: str) -> pd.DataFrame:
    csv_path = Path(path)
    if not csv_path.exists():
        raise FileNotFoundError(f"{label} file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df = normalize_dataframe_strings(df)
    validate_required_columns(df, required_columns, label)
    return df


def init_history_file() -> pd.DataFrame:
    history_path = Path(CONFIG.history_csv)
    if history_path.exists():
        history_df = pd.read_csv(history_path)
        history_df = normalize_dataframe_strings(history_df)
        validate_required_columns(history_df, HISTORY_REQUIRED_COLUMNS, "History CSV")
        return history_df

    empty_history = pd.DataFrame(columns=sorted(HISTORY_REQUIRED_COLUMNS))
    atomic_write_csv(empty_history, history_path)
    return empty_history


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    os.replace(tmp_path, path)


@st.cache_data(show_spinner=False)
def load_app_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    products_df = load_csv_checked(CONFIG.products_csv, PRODUCTS_REQUIRED_COLUMNS, "Products CSV")
    tenders_df = load_csv_checked(CONFIG.tenders_csv, TENDERS_REQUIRED_COLUMNS, "Tenders CSV")

    invalid_importance = set(products_df["importance"].dropna().unique()) - VALID_IMPORTANCE
    if invalid_importance:
        raise ValueError(
            f"Products CSV contains invalid importance values: {', '.join(sorted(map(str, invalid_importance)))}"
        )

    return products_df, tenders_df


def file_size_mb(uploaded_file) -> float:
    return len(uploaded_file.getbuffer()) / (1024 * 1024)


def save_uploaded_file(uploaded_file) -> Path:
    safe_name = sanitize_filename(uploaded_file.name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    final_name = f"{timestamp}_{safe_name}"
    output_path = Path(CONFIG.upload_dir) / final_name

    with output_path.open("wb") as handle:
        handle.write(uploaded_file.getbuffer())

    return output_path


def extract_pdf_text(uploaded_file, max_pages: int) -> tuple[str, int]:
    try:
        pdf_bytes = uploaded_file.getvalue()
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid or unreadable PDF: {exc}") from exc

    extracted_pages: list[str] = []
    total_pages = len(reader.pages)

    for index, page in enumerate(reader.pages[:max_pages]):
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:
            logging.warning("Failed to extract text from page %s: %s", index + 1, exc)
            page_text = ""
        if page_text.strip():
            extracted_pages.append(page_text.strip())

    return "\n".join(extracted_pages), total_pages


def calculate_keyword_score(tender_text: str, keywords: str) -> tuple[float, str]:
    keyword_list = [k.strip().lower() for k in str(keywords).split("|") if k.strip()]
    best_score = 0.0
    matched_keyword = ""

    for keyword in keyword_list:
        if keyword in tender_text:
            return 100.0, keyword

        score = float(fuzz.partial_ratio(keyword, tender_text))
        if score > best_score:
            best_score = score
            matched_keyword = keyword

    return best_score, matched_keyword


def find_evidence_line(original_text: str, keyword: str, max_chars: int = 300) -> str:
    if not keyword:
        return "No evidence found"

    for line in original_text.splitlines():
        if keyword.lower() in line.lower():
            return line.strip()[:max_chars]

    return "Evidence not clearly found"


def get_weight(importance: str) -> int:
    weights = {"High": 3, "Medium": 2, "Low": 1}
    return weights.get(importance, 1)


def classify_match(score: float) -> tuple[str, float]:
    if score >= CONFIG.exact_match_threshold:
        return "Matched", 1.0
    if score >= CONFIG.partial_match_threshold:
        return "Partial Match", 0.5
    return "Gap", 0.0


def analyze_product_match(original_text: str, product_specs: pd.DataFrame) -> tuple[float, str, str, int, pd.DataFrame]:
    tender_text = clean_text(original_text)
    results: list[dict] = []
    total_weight = 0
    achieved_weight = 0.0
    high_gaps = 0

    for _, row in product_specs.iterrows():
        importance = row["importance"]
        weight = get_weight(importance)
        total_weight += weight

        score, matched_keyword = calculate_keyword_score(tender_text, row["keywords"])
        status, achievement_factor = classify_match(score)

        if status == "Gap" and importance == "High":
            high_gaps += 1

        achieved_weight += weight * achievement_factor
        evidence = find_evidence_line(original_text, matched_keyword)

        results.append(
            {
                "Product": row["product_name"],
                "Spec Name": row["spec_name"],
                "Company Spec": row["spec_value"],
                "Importance": importance,
                "Status": status,
                "Match Score": round(score, 2),
                "Matched Keyword": matched_keyword,
                "Tender Evidence": evidence,
            }
        )

    match_percentage = round((achieved_weight / total_weight) * 100, 2) if total_weight else 0.0

    if match_percentage >= 75 and high_gaps == 0:
        recommendation = "BID"
        risk = "Low"
    elif match_percentage >= 55:
        recommendation = "BID WITH CLARIFICATION"
        risk = "Medium"
    else:
        recommendation = "DO NOT BID / PRODUCT GAP"
        risk = "High"

    return match_percentage, risk, recommendation, high_gaps, pd.DataFrame(results)


def compare_all_products(tender_text: str, products_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict] = []
    detail_frames: list[pd.DataFrame] = []

    for product in sorted(products_df["product_name"].dropna().unique()):
        product_specs = products_df[products_df["product_name"] == product]
        score, risk, recommendation, high_gaps, details_df = analyze_product_match(tender_text, product_specs)

        summary_rows.append(
            {
                "Product": product,
                "Technical Match %": score,
                "Risk": risk,
                "High Gaps": high_gaps,
                "Recommendation": recommendation,
            }
        )
        detail_frames.append(details_df)

    summary_df = pd.DataFrame(summary_rows).sort_values(
        by=["Technical Match %", "High Gaps"],
        ascending=[False, True],
        ignore_index=True,
    )
    details_df = pd.concat(detail_frames, ignore_index=True) if detail_frames else pd.DataFrame()
    return summary_df, details_df


def generate_compliance(details_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []

    for _, row in details_df.iterrows():
        if row["Status"] == "Matched":
            response = f"We comply. Our system provides {row['Company Spec']} for {row['Spec Name']}."
        elif row["Status"] == "Partial Match":
            response = (
                f"Partially compliant. Our system provides {row['Company Spec']}, "
                f"subject to technical clarification."
            )
        else:
            response = f"Not clearly available or requires clarification for {row['Spec Name']}."

        rows.append(
            {
                "Requirement": row["Spec Name"],
                "Company Spec": row["Company Spec"],
                "Status": row["Status"],
                "Compliance Response": response,
            }
        )

    return pd.DataFrame(rows)


def save_history(tender_name: str, product: str, score: float, risk: str, recommendation: str) -> None:
    history_path = Path(CONFIG.history_csv)
    history_df = init_history_file()

    new_row = pd.DataFrame(
        [
            {
                "tender_name": tender_name.strip(),
                "product": product.strip(),
                "match_score": round(float(score), 2),
                "risk": risk.strip(),
                "recommendation": recommendation.strip(),
                "created_at": utc_now_iso(),
            }
        ]
    )

    final_df = pd.concat([history_df, new_row], ignore_index=True)
    atomic_write_csv(final_df, history_path)


def autosize_worksheet_columns(worksheet) -> None:
    for column_cells in worksheet.columns:
        max_length = 0
        column_index = column_cells[0].column
        for cell in column_cells:
            cell_value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(cell_value))
        worksheet.column_dimensions[get_column_letter(column_index)].width = min(max_length + 2, 60)


def create_excel_report(
    tender_name: str,
    summary_df: pd.DataFrame,
    details_df: pd.DataFrame,
    compliance_df: pd.DataFrame,
) -> Path:
    safe_name = sanitize_slug(tender_name)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    file_path = Path(CONFIG.report_dir) / f"{safe_name}_{timestamp}_report.xlsx"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        details_df.to_excel(writer, sheet_name="Gap Analysis", index=False)
        compliance_df.to_excel(writer, sheet_name="Compliance", index=False)

        for sheet_name in ("Summary", "Gap Analysis", "Compliance"):
            autosize_worksheet_columns(writer.book[sheet_name])

    return file_path


def highlight_history(row: pd.Series) -> list[str]:
    recommendation = row.get("recommendation", "")
    if recommendation == "BID":
        return ["background-color: #DCFCE7; color: #14532D"] * len(row)
    if recommendation == "BID WITH CLARIFICATION":
        return ["background-color: #FEF3C7; color: #78350F"] * len(row)
    if recommendation == "DO NOT BID / PRODUCT GAP":
        return ["background-color: #FEE2E2; color: #7F1D1D"] * len(row)
    return [""] * len(row)


def highlight_gap_status(row: pd.Series) -> list[str]:
    status = row.get("Status", "")
    if status == "Matched":
        return ["background-color: #DCFCE7; color: #14532D"] * len(row)
    if status == "Partial Match":
        return ["background-color: #FEF3C7; color: #78350F"] * len(row)
    if status == "Gap":
        return ["background-color: #FEE2E2; color: #7F1D1D"] * len(row)
    return [""] * len(row)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            :root {
                --bg: #0b1220;
                --surface: #111827;
                --surface-soft: #172033;
                --card: rgba(255,255,255,0.06);
                --border: rgba(255,255,255,0.10);
                --text: #e5e7eb;
                --muted: #94a3b8;
                --primary: #60a5fa;
                --success-bg: #dcfce7;
                --success-text: #14532d;
                --warn-bg: #fef3c7;
                --warn-text: #78350f;
                --danger-bg: #fee2e2;
                --danger-text: #7f1d1d;
            }

            .stApp {
                background:
                    radial-gradient(circle at top right, rgba(96,165,250,0.10), transparent 26%),
                    linear-gradient(180deg, #0b1220 0%, #0f172a 100%);
            }

            .block-container {
                padding-top: 1.5rem;
                padding-bottom: 2rem;
                max-width: 1400px;
            }

            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #0b1220 0%, #111827 100%);
                border-right: 1px solid rgba(255,255,255,0.08);
            }

            [data-testid="stSidebar"] * {
                color: #e5e7eb;
            }

            div[data-testid="stMetric"] {
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 18px;
                padding: 16px 18px;
                box-shadow: 0 10px 30px rgba(0,0,0,0.18);
            }

            div[data-testid="stMetricLabel"] {
                color: #94a3b8;
            }

            div[data-testid="stMetricValue"] {
                color: #f8fafc;
            }

            .hero {
                padding: 28px 30px;
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 24px;
                background:
                    linear-gradient(135deg, rgba(96,165,250,0.18), rgba(15,23,42,0.30)),
                    rgba(255,255,255,0.04);
                box-shadow: 0 18px 50px rgba(0,0,0,0.25);
                margin-bottom: 1.2rem;
            }

            .hero h1 {
                margin: 0;
                font-size: 2rem;
                font-weight: 700;
                color: #f8fafc;
                letter-spacing: -0.02em;
            }

            .hero p {
                margin: 0.55rem 0 0 0;
                color: #cbd5e1;
                max-width: 900px;
                font-size: 0.98rem;
            }

            .section-title {
                margin-top: 0.5rem;
                margin-bottom: 0.35rem;
                font-size: 1.15rem;
                font-weight: 700;
                color: #f8fafc;
            }

            .section-subtitle {
                margin-top: 0;
                margin-bottom: 0.9rem;
                color: #94a3b8;
                font-size: 0.93rem;
            }

            .stat-card {
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 18px;
                padding: 18px;
                min-height: 108px;
                box-shadow: 0 12px 30px rgba(0,0,0,0.18);
            }

            .stat-label {
                color: #94a3b8;
                font-size: 0.84rem;
                margin-bottom: 0.45rem;
            }

            .stat-value {
                color: #f8fafc;
                font-size: 1.55rem;
                font-weight: 700;
                line-height: 1.1;
            }

            .stat-help {
                color: #cbd5e1;
                font-size: 0.86rem;
                margin-top: 0.55rem;
            }

            .badge {
                display: inline-block;
                padding: 0.38rem 0.7rem;
                border-radius: 999px;
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.01em;
                border: 1px solid transparent;
            }

            .badge-success {
                background: var(--success-bg);
                color: var(--success-text);
            }

            .badge-warning {
                background: var(--warn-bg);
                color: var(--warn-text);
            }

            .badge-danger {
                background: var(--danger-bg);
                color: var(--danger-text);
            }

            .panel {
                background: rgba(255,255,255,0.05);
                border: 1px solid rgba(255,255,255,0.08);
                border-radius: 20px;
                padding: 1rem 1rem 0.75rem 1rem;
                box-shadow: 0 12px 30px rgba(0,0,0,0.16);
            }

            .caption-note {
                color: #94a3b8;
                font-size: 0.85rem;
                margin-top: -0.2rem;
                margin-bottom: 0.9rem;
            }

            .quick-list {
                margin: 0;
                padding-left: 1.05rem;
                color: #cbd5e1;
            }

            .quick-list li {
                margin-bottom: 0.35rem;
            }

            .sidebar-brand {
                padding: 0.8rem 0 1rem 0;
            }

            .sidebar-brand h2 {
                margin: 0;
                color: #f8fafc;
                font-size: 1.15rem;
            }

            .sidebar-brand p {
                margin: 0.35rem 0 0 0;
                color: #94a3b8;
                font-size: 0.86rem;
            }

            .small-muted {
                color: #94a3b8;
                font-size: 0.85rem;
            }

            .stTabs [data-baseweb="tab-list"] {
                gap: 0.5rem;
            }

            .stTabs [data-baseweb="tab"] {
                border-radius: 12px;
                padding-left: 1rem;
                padding-right: 1rem;
                background: rgba(255,255,255,0.04);
            }

            .stTabs [aria-selected="true"] {
                background: rgba(96,165,250,0.18) !important;
            }

            .stTextInput > div > div,
            .stTextArea textarea,
            .stSelectbox > div > div,
            .stRadio > div,
            .stFileUploader > div {
                border-radius: 14px !important;
            }

            .stButton button,
            .stDownloadButton button {
                border-radius: 14px !important;
                font-weight: 600 !important;
                min-height: 42px;
            }

            .empty-state {
                text-align: center;
                padding: 2rem 1rem;
                border: 1px dashed rgba(255,255,255,0.16);
                border-radius: 18px;
                background: rgba(255,255,255,0.03);
                color: #cbd5e1;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="section-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def render_stat_card(label: str, value: str, help_text: str = "") -> None:
    st.markdown(
        f"""
        <div class="stat-card">
            <div class="stat-label">{label}</div>
            <div class="stat-value">{value}</div>
            <div class="stat-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def recommendation_badge(label: str) -> str:
    if label == "BID":
        klass = "badge badge-success"
    elif label == "BID WITH CLARIFICATION":
        klass = "badge badge-warning"
    else:
        klass = "badge badge-danger"
    return f'<span class="{klass}">{label}</span>'


def risk_badge(label: str) -> str:
    if label == "Low":
        klass = "badge badge-success"
    elif label == "Medium":
        klass = "badge badge-warning"
    else:
        klass = "badge badge-danger"
    return f'<span class="{klass}">{label}</span>'


def format_history_for_display(history_df: pd.DataFrame) -> pd.DataFrame:
    display_df = history_df.copy()
    if display_df.empty:
        return display_df

    if "match_score" in display_df.columns:
        numeric_scores = pd.to_numeric(display_df["match_score"], errors="coerce")
        display_df["match_score"] = numeric_scores.map(lambda x: f"{x:.2f}%" if pd.notna(x) else "")

    display_df = display_df.rename(
        columns={
            "tender_name": "Tender Name",
            "product": "Product",
            "match_score": "Match Score",
            "risk": "Risk",
            "recommendation": "Recommendation",
            "created_at": "Created At",
        }
    )
    return display_df


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="empty-state">
            <h4 style="margin-bottom:0.35rem;color:#f8fafc;">{title}</h4>
            <div>{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard() -> None:
    history_df = init_history_file()
    render_hero(
        "Tender Intelligence Dashboard",
        "Track bid readiness, monitor risk, and review recent tender analyses in one executive-friendly workspace.",
    )

    if history_df.empty:
        total_analysed = 0
        avg_score = 0.0
        bid_count = 0
        high_risk_count = 0
    else:
        numeric_scores = pd.to_numeric(history_df["match_score"], errors="coerce").fillna(0)
        total_analysed = len(history_df)
        avg_score = round(float(numeric_scores.mean()), 2)
        bid_count = int((history_df["recommendation"] == "BID").sum())
        high_risk_count = int((history_df["risk"] == "High").sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Total Analyses", str(total_analysed), "Completed tender evaluations")
    with c2:
        render_stat_card("Average Match", f"{avg_score:.2f}%", "Portfolio-wide technical fit")
    with c3:
        render_stat_card("Bid Recommended", str(bid_count), "High-confidence opportunities")
    with c4:
        render_stat_card("High Risk", str(high_risk_count), "Requires caution or no-bid")

    left, right = st.columns([1.5, 1])

    with left:
        render_section_header("Recent Tender Analysis", "Latest decisions and technical outcomes")
        if history_df.empty:
            render_empty_state(
                "No analysis yet",
                "Run your first tender assessment from the Analyze Tender page to populate this dashboard.",
            )
        else:
            recent_df = format_history_for_display(history_df.tail(10).iloc[::-1].reset_index(drop=True))
            styled_df = recent_df.style.apply(highlight_history, axis=1)
            st.dataframe(styled_df, use_container_width=True, height=420)

    with right:
        render_section_header("Portfolio Insights", "Quick performance snapshot")
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        if history_df.empty:
            st.markdown(
                """
                <ul class="quick-list">
                    <li>Upload a tender PDF to generate your first benchmark.</li>
                    <li>Use “Compare All Products” to identify best-fit products.</li>
                    <li>Download the Excel report for internal review.</li>
                </ul>
                """,
                unsafe_allow_html=True,
            )
        else:
            score_chart_df = history_df.copy()
            score_chart_df["match_score"] = pd.to_numeric(score_chart_df["match_score"], errors="coerce").fillna(0)
            score_chart_df = score_chart_df.tail(12)

            recommendation_counts = (
                history_df["recommendation"]
                .value_counts()
                .rename_axis("Recommendation")
                .reset_index(name="Count")
                .set_index("Recommendation")
            )

            st.caption("Match score trend")
            st.line_chart(score_chart_df.set_index("created_at")["match_score"], height=220)

            st.caption("Recommendation mix")
            st.bar_chart(recommendation_counts, height=220)
        st.markdown("</div>", unsafe_allow_html=True)


def render_tender_scout(tenders_df: pd.DataFrame) -> None:
    render_hero(
        "Tender Scout",
        "Review tender leads from your current dataset and narrow them by product hint before qualification.",
    )

    col1, col2 = st.columns([1, 1])
    with col1:
        options = ["All"] + sorted([x for x in tenders_df["product_hint"].dropna().unique() if str(x).strip()])
        product_filter = st.selectbox("Filter by Product", options)
    with col2:
        query = st.text_input("Search within tender leads", placeholder="Type any keyword...").strip().lower()

    filtered_df = tenders_df.copy()
    if product_filter != "All":
        filtered_df = filtered_df[filtered_df["product_hint"] == product_filter]

    if query:
        mask = filtered_df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False))
        filtered_df = filtered_df[mask.any(axis=1)]

    render_section_header("Tender Lead List", "Prototype data source for qualification and scouting")
    if filtered_df.empty:
        render_empty_state("No tender leads found", "Try clearing filters or updating your CSV source.")
    else:
        st.dataframe(filtered_df, use_container_width=True, height=520)

    st.info("Prototype note: replace this CSV-backed list with a live tender ingestion pipeline when ready.")


def render_analysis(products_df: pd.DataFrame) -> None:
    render_hero(
        "AI Specs Matcher",
        "Upload a tender PDF, compare requirements against your product specs, and generate a compliance-ready output.",
    )

    left, right = st.columns([1.2, 0.8])

    with left:
        render_section_header("Analysis Setup", "Provide tender metadata, upload a file, and choose the matching mode")

        with st.form("analysis_form", clear_on_submit=False):
            tender_name = st.text_input(
                "Tender Name",
                placeholder="e.g. City Hospital ICU Equipment Procurement",
            ).strip()

            analysis_mode = st.radio(
                "Analysis Mode",
                ["Compare All Products", "Select One Product"],
                horizontal=True,
            )

            product_options = sorted(products_df["product_name"].dropna().unique())
            selected_product = None
            if analysis_mode == "Select One Product":
                selected_product = st.selectbox("Select Product", product_options)

            uploaded_file = st.file_uploader("Upload Tender PDF", type=["pdf"])
            submitted = st.form_submit_button("Run Analysis", type="primary", use_container_width=True)

    with right:
        render_section_header("Guidance", "Use these inputs for the most reliable result")
        st.markdown(
            """
            <div class="panel">
                <ul class="quick-list">
                    <li>Use text-based PDFs for best extraction quality.</li>
                    <li>Maximum supported size: 25 MB.</li>
                    <li>Up to 20 pages are analyzed per file.</li>
                    <li>Choose “Compare All Products” for best-fit discovery.</li>
                    <li>Choose “Select One Product” for focused bid/no-bid assessment.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        render_section_header("Current Catalog", "Available products in matcher database")
        st.markdown(
            f"""
            <div class="panel">
                <div class="small-muted">Products loaded</div>
                <div style="font-size:1.7rem;font-weight:700;color:#f8fafc;">{products_df['product_name'].nunique()}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if not submitted:
        return

    if not tender_name:
        st.error("Please enter tender name.")
        return

    if not uploaded_file:
        st.error("Please upload a tender PDF.")
        return

    size_mb = file_size_mb(uploaded_file)
    if size_mb > CONFIG.max_upload_size_mb:
        st.error(f"Uploaded PDF is too large: {size_mb:.2f} MB. Limit is {CONFIG.max_upload_size_mb} MB.")
        return

    try:
        with st.spinner("Uploading and processing PDF..."):
            save_uploaded_file(uploaded_file)
            tender_text, total_pages = extract_pdf_text(uploaded_file, CONFIG.max_pdf_pages)
    except Exception as exc:
        logging.exception("PDF processing failed")
        st.error(f"Failed to process PDF: {exc}")
        return

    if not tender_text.strip():
        st.error("No readable text found in this PDF. It may be scanned or image-based and requires OCR.")
        return

    st.success(
        f"PDF processed successfully. Total pages: {total_pages}. "
        f"Analyzed up to {CONFIG.max_pdf_pages} pages."
    )

    with st.expander("Preview extracted tender text", expanded=False):
        st.text_area("Extracted Text", tender_text[:5000], height=300)

    if analysis_mode == "Select One Product":
        if selected_product is None:
            st.error("Please select a product.")
            return

        product_specs = products_df[products_df["product_name"] == selected_product]

        with st.expander("Preview selected product specs", expanded=False):
            st.dataframe(product_specs, use_container_width=True, height=260)

        with st.spinner("Analyzing tender..."):
            score, risk, recommendation, high_gaps, result_df = analyze_product_match(tender_text, product_specs)
            compliance_df = generate_compliance(result_df)
            summary_df = pd.DataFrame(
                [
                    {
                        "Tender Name": tender_name,
                        "Product": selected_product,
                        "Technical Match %": score,
                        "Risk": risk,
                        "High Gaps": high_gaps,
                        "Recommendation": recommendation,
                    }
                ]
            )
            save_history(tender_name, selected_product, score, risk, recommendation)
            report_path = create_excel_report(tender_name, summary_df, result_df, compliance_df)

        render_analysis_result(
            score=score,
            risk=risk,
            high_gaps=high_gaps,
            recommendation=recommendation,
            summary_text=(
                f"This tender was analyzed against {selected_product}. "
                f"The system found {score}% technical match with {high_gaps} high-priority gaps."
            ),
            summary_df=summary_df,
            details_df=result_df,
            compliance_df=compliance_df,
            report_path=report_path,
            report_button_label="Download Excel Report",
        )

    else:
        with st.spinner("Comparing all products..."):
            summary_df, details_df = compare_all_products(tender_text, products_df)
            best_row = summary_df.iloc[0]
            best_product = str(best_row["Product"])
            best_score = float(best_row["Technical Match %"])
            best_risk = str(best_row["Risk"])
            best_recommendation = str(best_row["Recommendation"])
            best_high_gaps = int(best_row["High Gaps"])

            best_details_df = details_df[details_df["Product"] == best_product]
            compliance_df = generate_compliance(best_details_df)

            save_history(tender_name, best_product, best_score, best_risk, best_recommendation)
            report_path = create_excel_report(tender_name, summary_df, details_df, compliance_df)

        render_analysis_result(
            score=best_score,
            risk=best_risk,
            high_gaps=best_high_gaps,
            recommendation=best_recommendation,
            summary_text=(
                f"Best-fit product is {best_product} with a technical match of {best_score}%."
            ),
            summary_df=summary_df,
            details_df=details_df,
            compliance_df=compliance_df,
            report_path=report_path,
            report_button_label="Download Excel Report",
            success_message=(
                f"Best Fit: {best_product} | Match: {best_score}% | Recommendation: {best_recommendation}"
            ),
        )


def render_analysis_result(
    *,
    score: float,
    risk: str,
    high_gaps: int,
    recommendation: str,
    summary_text: str,
    summary_df: pd.DataFrame,
    details_df: pd.DataFrame,
    compliance_df: pd.DataFrame,
    report_path: Path,
    report_button_label: str,
    success_message: str | None = None,
) -> None:
    render_section_header("Analysis Outcome", "Decision-ready summary and supporting evidence")

    if success_message:
        st.success(success_message)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_stat_card("Technical Match", f"{score:.2f}%", "Weighted fit against target specs")
    with c2:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">Risk</div>
                <div style="margin-top:0.35rem;">{risk_badge(risk)}</div>
                <div class="stat-help">Commercial and technical confidence</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        render_stat_card("High Gaps", str(high_gaps), "Critical unmatched requirements")
    with c4:
        st.markdown(
            f"""
            <div class="stat-card">
                <div class="stat-label">Recommendation</div>
                <div style="margin-top:0.35rem;">{recommendation_badge(recommendation)}</div>
                <div class="stat-help">Bid decision support</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Summary", "Gap Analysis", "Compliance"])

    with tab1:
        left, right = st.columns([1.25, 0.75])
        with left:
            render_section_header("Executive Summary")
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            st.write(summary_text)
            st.markdown(
                f"""
                <p class="caption-note">
                    Recommendation: <strong>{recommendation}</strong> &nbsp; | &nbsp;
                    Risk: <strong>{risk}</strong> &nbsp; | &nbsp;
                    High-priority gaps: <strong>{high_gaps}</strong>
                </p>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

        with right:
            render_section_header("Export")
            with report_path.open("rb") as file_handle:
                st.download_button(
                    report_button_label,
                    data=file_handle.read(),
                    file_name=report_path.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    with tab2:
        header = "Product Comparison Summary" if len(summary_df) > 1 else "Summary"
        render_section_header(header, "Ranked technical fit across available products")
        st.dataframe(summary_df, use_container_width=True, height=420)

    with tab3:
        render_section_header("Detailed Gap Analysis", "Requirement-level evidence, status, and match score")
        styled_details = details_df.style.apply(highlight_gap_status, axis=1)
        st.dataframe(styled_details, use_container_width=True, height=520)

    with tab4:
        render_section_header("Compliance Writer", "Draft-ready compliance statements based on assessed requirements")
        st.dataframe(compliance_df, use_container_width=True, height=420)

        compliance_text = "\n\n".join(
            f"Requirement: {row['Requirement']}\nCompliance: {row['Compliance Response']}"
            for _, row in compliance_df.iterrows()
        )
        st.text_area("Generated Compliance Text", compliance_text, height=320)


def render_history() -> None:
    history_df = init_history_file()

    render_hero(
        "Tender History",
        "Review prior analyses, filter decisions, and track bid confidence over time.",
    )

    if history_df.empty:
        render_empty_state("No tender history available", "Run an analysis to start building your bid intelligence log.")
        return

    col1, col2, col3 = st.columns([1, 1, 1.2])
    with col1:
        risk_filter = st.selectbox("Filter by Risk", ["All"] + sorted(history_df["risk"].dropna().unique().tolist()))
    with col2:
        rec_filter = st.selectbox(
            "Filter by Recommendation",
            ["All"] + sorted(history_df["recommendation"].dropna().unique().tolist()),
        )
    with col3:
        query = st.text_input("Search history", placeholder="Tender, product, recommendation...").strip().lower()

    filtered_df = history_df.copy()

    if risk_filter != "All":
        filtered_df = filtered_df[filtered_df["risk"] == risk_filter]

    if rec_filter != "All":
        filtered_df = filtered_df[filtered_df["recommendation"] == rec_filter]

    if query:
        mask = filtered_df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False))
        filtered_df = filtered_df[mask.any(axis=1)]

    render_section_header("Analysis Log", "Latest tender assessments and outcomes")
    if filtered_df.empty:
        render_empty_state("No matching history rows", "Try adjusting filters or search terms.")
        return

    display_df = format_history_for_display(filtered_df.iloc[::-1].reset_index(drop=True))
    styled_df = display_df.style.apply(highlight_history, axis=1)
    st.dataframe(styled_df, use_container_width=True, height=560)


def render_product_specs(products_df: pd.DataFrame) -> None:
    render_hero(
        "Product Specs Database",
        "Manage the specification library used by the matcher to score tender requirements.",
    )

    col1, col2 = st.columns([1, 1.2])
    with col1:
        product_filter = st.selectbox(
            "Filter by Product",
            ["All"] + sorted(products_df["product_name"].dropna().unique().tolist()),
        )
    with col2:
        query = st.text_input("Search specs", placeholder="Specification name, value, or keyword...").strip().lower()

    filtered_df = products_df.copy()

    if product_filter != "All":
        filtered_df = filtered_df[filtered_df["product_name"] == product_filter]

    if query:
        mask = filtered_df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False))
        filtered_df = filtered_df[mask.any(axis=1)]

    stat1, stat2, stat3 = st.columns(3)
    with stat1:
        render_stat_card("Products", str(products_df["product_name"].nunique()), "Unique catalog entries")
    with stat2:
        render_stat_card("Specifications", str(len(filtered_df)), "Rows in current view")
    with stat3:
        render_stat_card("High Priority Specs", str((filtered_df["importance"] == "High").sum()), "Critical requirements")

    render_section_header("Specification Library", "Source data used for tender matching")
    if filtered_df.empty:
        render_empty_state("No specs found", "Try clearing filters or checking your product catalog CSV.")
        return

    st.dataframe(filtered_df, use_container_width=True, height=560)


def render_sidebar_menu() -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <h2>Tender AI</h2>
            <p>Bid intelligence and compliance workspace</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Navigate core workflows")
    menu = st.sidebar.radio(
        "Navigation",
        [
            "Dashboard",
            "Tender Scout",
            "Analyze Tender",
            "Tender History",
            "Product Specs",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        """
        <div class="small-muted">
            <strong>Workflow</strong><br/>
            1. Upload tender PDF<br/>
            2. Compare against products<br/>
            3. Review gaps and recommendation<br/>
            4. Export the Excel report
        </div>
        """,
        unsafe_allow_html=True,
    )
    return menu


def main() -> None:
    setup_logging()
    ensure_directories()

    st.set_page_config(
        page_title=CONFIG.page_title,
        layout=CONFIG.layout,
        page_icon="📑",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()

    try:
        products_df, tenders_df = load_app_data()
        init_history_file()
    except Exception as exc:
        logging.exception("Startup failed")
        st.error(f"Application failed to start: {exc}")
        st.stop()

    menu = render_sidebar_menu()

    if menu == "Dashboard":
        render_dashboard()
    elif menu == "Tender Scout":
        render_tender_scout(tenders_df)
    elif menu == "Analyze Tender":
        render_analysis(products_df)
    elif menu == "Tender History":
        render_history()
    elif menu == "Product Specs":
        render_product_specs(products_df)


if __name__ == "__main__":
    main()