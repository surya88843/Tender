"""Pure tender-vs-spec matching engine.

Extracted from app.py so it can be reused by headless jobs (the CPPP ingest
pipeline) without importing Streamlit. app.py imports these functions, so the
Streamlit UI and the background fetcher score tenders through the exact same
code — no drift in bid recommendations.

Behaviour is identical to the original in-app implementation; thresholds that
were previously literals / AppConfig fields are now module constants.
"""

from __future__ import annotations

import re

import pandas as pd
from rapidfuzz import fuzz

# Match classification thresholds (were AppConfig.exact/partial_match_threshold)
EXACT_MATCH_THRESHOLD = 85.0
PARTIAL_MATCH_THRESHOLD = 65.0

# Recommendation thresholds (were literals inside analyze_product_match)
BID_MATCH_THRESHOLD = 75.0
CLARIFY_MATCH_THRESHOLD = 55.0

IMPORTANCE_WEIGHTS = {"High": 3, "Medium": 2, "Low": 1}


def clean_text(text: str) -> str:
    normalized = str(text).lower().strip()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized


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
    return IMPORTANCE_WEIGHTS.get(importance, 1)


def classify_match(
    score: float,
    exact_threshold: float = EXACT_MATCH_THRESHOLD,
    partial_threshold: float = PARTIAL_MATCH_THRESHOLD,
) -> tuple[str, float]:
    if score >= exact_threshold:
        return "Matched", 1.0
    if score >= partial_threshold:
        return "Partial Match", 0.5
    return "Gap", 0.0


def analyze_product_match(
    original_text: str, product_specs: pd.DataFrame
) -> tuple[float, str, str, int, pd.DataFrame]:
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

    if match_percentage >= BID_MATCH_THRESHOLD and high_gaps == 0:
        recommendation = "BID"
        risk = "Low"
    elif match_percentage >= CLARIFY_MATCH_THRESHOLD:
        recommendation = "BID WITH CLARIFICATION"
        risk = "Medium"
    else:
        recommendation = "DO NOT BID / PRODUCT GAP"
        risk = "High"

    return match_percentage, risk, recommendation, high_gaps, pd.DataFrame(results)


def compare_all_products(
    tender_text: str, products_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows: list[dict] = []
    detail_frames: list[pd.DataFrame] = []

    for product in sorted(products_df["product_name"].dropna().unique()):
        product_specs = products_df[products_df["product_name"] == product]
        score, risk, recommendation, high_gaps, details_df = analyze_product_match(
            tender_text, product_specs
        )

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
