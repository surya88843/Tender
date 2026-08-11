"""Live tender ingestion pipeline.

Flow:  fetch listings (CPPP/GePNIC)  →  keyword screen on titles
       →  download & extract each tender's documents  →  score against
       products.csv with the shared matcher  →  write a live tenders store
       (and append to tender_history.csv in the app's format).

Runs headless — imports the pure matcher from ``matching`` and never touches
Streamlit, so it is safe to run from cron or a worker.

Examples
--------
Central CPPP, first 2 listing pages, download docs, dry rate limit:
    python ingest.py --source CPPP --max-pages 2 --min-delay 3

A state GePNIC portal (same engine, different base URL):
    python ingest.py --base-url https://mahatenders.gov.in/nicgep \\
        --source MAHATENDERS --state Maharashtra --max-pages 1

Quick offline check of the pipeline against the bundled fixture (no network):
    python ingest.py --from-fixture
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from matching import compare_all_products
from sources import CPPPAdapter, PoliteSession, Tender, screen_by_keywords
from sources.base import DEFAULT_HEADERS  # noqa: F401  (exported for callers)

logger = logging.getLogger("ingest")

PRODUCTS_CSV = "products.csv"
HISTORY_CSV = "tender_history.csv"
LIVE_STORE_CSV = "live_tenders.csv"


def load_products(path: str = PRODUCTS_CSV) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    required = {"product_name", "keywords", "spec_name", "spec_value", "importance"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path} missing columns: {', '.join(sorted(missing))}")
    return df


def build_keyword_groups(products_df: pd.DataFrame) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for product, chunk in products_df.groupby("product_name"):
        kws: list[str] = []
        for raw in chunk["keywords"]:
            kws.extend(k.strip() for k in str(raw).split("|") if k.strip())
        groups[str(product)] = sorted(set(kws))
    return groups


def score_tender(tender: Tender, products_df: pd.DataFrame) -> dict:
    """Run the shared matcher on a tender's text; return the best product fit."""
    text = tender.raw_text or tender.title
    summary_df, _ = compare_all_products(text, products_df)
    best = summary_df.iloc[0] if not summary_df.empty else None
    return {
        "uid": tender.uid,
        "source": tender.source,
        "state": tender.state,
        "tender_id": tender.tender_id,
        "title": tender.title,
        "organisation": tender.organisation,
        "closing_date": tender.closing_date,
        "product_hint": tender.product_hint,
        "best_product": best["Product"] if best is not None else "",
        "match_score": float(best["Technical Match %"]) if best is not None else 0.0,
        "risk": best["Risk"] if best is not None else "",
        "recommendation": best["Recommendation"] if best is not None else "",
        "tender_url": tender.tender_url,
        "document_urls": " | ".join(tender.document_urls),
        "matched_on": "documents" if tender.raw_text else "title-only",
        "fetched_at": tender.fetched_at,
    }


def append_history(rows: list[dict], path: str = HISTORY_CSV) -> None:
    """Append scored tenders to tender_history.csv in the app's schema."""
    if not rows:
        return
    created = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    hist_rows = [
        {
            "tender_name": r["title"][:120],
            "product": r["best_product"],
            "match_score": round(r["match_score"], 2),
            "risk": r["risk"],
            "recommendation": r["recommendation"],
            "created_at": created,
        }
        for r in rows
    ]
    new_df = pd.DataFrame(hist_rows)
    hist_path = Path(path)
    if hist_path.exists():
        existing = pd.read_csv(hist_path)
        new_df = pd.concat([existing, new_df], ignore_index=True)
    new_df.to_csv(hist_path, index=False)


def run(
    tenders: list[Tender],
    products_df: pd.DataFrame,
    *,
    adapter: CPPPAdapter | None,
    download: bool,
    out_csv: str,
    write_history: bool,
) -> pd.DataFrame:
    keyword_groups = build_keyword_groups(products_df)
    screened = screen_by_keywords(tenders, keyword_groups)
    logger.info("Screened %s/%s tenders as relevant", len(screened), len(tenders))

    if download and adapter is not None:
        for i, t in enumerate(screened, 1):
            logger.info("Enriching %s/%s: %s", i, len(screened), t.tender_id or t.title[:40])
            adapter.enrich_with_documents(t, download=True)

    scored = [score_tender(t, products_df) for t in screened]
    result_df = pd.DataFrame(scored)

    if not result_df.empty:
        result_df = result_df.sort_values("match_score", ascending=False, ignore_index=True)
        result_df.to_csv(out_csv, index=False)
        logger.info("Wrote %s rows to %s", len(result_df), out_csv)
        if write_history:
            append_history(scored)

    return result_df


def _fixture_tenders() -> list[Tender]:
    from bs4 import BeautifulSoup

    adapter = CPPPAdapter()
    fixture = Path("sources/fixtures/cppp_latest_active_sample.html")
    soup = BeautifulSoup(fixture.read_text(), "lxml")
    return adapter._parse_listing(soup)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch and match live tenders (CPPP/GePNIC).")
    parser.add_argument("--base-url", default="https://eprocure.gov.in/eprocure")
    parser.add_argument("--source", default="CPPP")
    parser.add_argument("--state", default="")
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--min-delay", type=float, default=2.0)
    parser.add_argument("--no-download", action="store_true", help="Skip document fetch (title-only match)")
    parser.add_argument("--no-history", action="store_true", help="Do not append to tender_history.csv")
    parser.add_argument("--out", default=LIVE_STORE_CSV)
    parser.add_argument("--from-fixture", action="store_true", help="Offline pipeline check, no network")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    products_df = load_products()

    if args.from_fixture:
        tenders = _fixture_tenders()
        result = run(
            tenders, products_df,
            adapter=None, download=False, out_csv=args.out, write_history=not args.no_history,
        )
    else:
        session = PoliteSession(min_delay=args.min_delay)
        adapter = CPPPAdapter(
            base_url=args.base_url, source_name=args.source, state=args.state, session=session,
        )
        tenders = adapter.fetch_latest_active(max_pages=args.max_pages)
        result = run(
            tenders, products_df,
            adapter=adapter, download=not args.no_download, out_csv=args.out,
            write_history=not args.no_history,
        )

    if result.empty:
        print("No relevant tenders found.")
    else:
        cols = ["source", "tender_id", "best_product", "match_score", "recommendation", "title"]
        print(result[cols].to_string(index=False, max_colwidth=48))


if __name__ == "__main__":
    main()
