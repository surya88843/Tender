"""Offline tests for the CPPP/GePNIC parser.

These run without network access by feeding a saved fixture through the same
parsing path the live adapter uses. If the live portal returns 0 rows but
these pass, the DOM/selectors have drifted — update cppp.py, then update the
fixture to match.
"""

import sys
from pathlib import Path

from bs4 import BeautifulSoup

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sources.base import screen_by_keywords  # noqa: E402
from sources.cppp import CPPPAdapter  # noqa: E402

FIXTURE = Path(__file__).resolve().parents[1] / "sources" / "fixtures" / "cppp_latest_active_sample.html"


def _parse_fixture():
    adapter = CPPPAdapter()
    soup = BeautifulSoup(FIXTURE.read_text(), "lxml")
    return adapter, adapter._parse_listing(soup)


def test_parses_all_rows():
    _, tenders = _parse_fixture()
    assert len(tenders) == 4, f"expected 4 tenders, got {len(tenders)}"


def test_fields_extracted():
    _, tenders = _parse_fixture()
    first = tenders[0]
    assert "C-Arm" in first.title
    assert first.tender_id == "2026_HEALTH_789012_1"
    assert first.closing_date == "25-Aug-2026 03:00 PM"
    assert "AIIMS New Delhi" in first.organisation
    assert first.source == "CPPP"
    assert first.tender_url.startswith("https://eprocure.gov.in/eprocure/app")
    assert first.uid  # stable dedup id present


def test_pagination_detected():
    adapter, _ = _parse_fixture()
    soup = BeautifulSoup(FIXTURE.read_text(), "lxml")
    nxt = adapter._find_next_page(soup)
    assert nxt and "pageNo=2" in nxt


def test_keyword_screen_tags_products():
    _, tenders = _parse_fixture()
    keyword_groups = {
        "C-Arm": ["c-arm", "c arm", "image intensifier"],
        "MDR": ["mobile digital radiography", "flat panel detector"],
        "Ultraportable": ["ultraportable", "portable", "digital detector"],
    }
    kept = screen_by_keywords(tenders, keyword_groups)
    titles = {t.title.split(",")[0][:20]: t.product_hint for t in kept}
    # The road-works tender must be screened out; the 3 imaging ones kept.
    assert len(kept) == 3, f"expected 3 imaging tenders, got {len(kept)}"
    assert all("road" not in t.title.lower() for t in kept)
    assert any("C-Arm" in t.product_hint for t in kept)
    assert any("MDR" in t.product_hint for t in kept)


if __name__ == "__main__":
    tests = [
        test_parses_all_rows,
        test_fields_extracted,
        test_pagination_detected,
        test_keyword_screen_tags_products,
    ]
    failures = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"FAIL  {t.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
