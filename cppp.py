"""CPPP (eprocure.gov.in) tender source adapter.

CPPP and the state e-procurement portals all run on NIC's **GePNIC** engine,
which serves its public views from ``<base>/app`` using
``?page=<Component>&service=page`` parameters. Because the markup is shared,
this adapter is parametrised by ``base_url`` and works — with at most minor
selector tweaks — for the state GePNIC portals too (etenders.gov.in, state
sites, defproc.gov.in, ...).

What this adapter does NOT do:
  * bypass CAPTCHAs — it uses the *browse* views (Latest Active Tenders /
    Tenders by Organisation), which are guest-accessible and CAPTCHA-free,
    rather than the Advanced Search form which is CAPTCHA-gated.
  * submit bids or touch anything requiring login.

IMPORTANT: the CSS/table selectors and column order below reflect GePNIC's
standard markup, but the live DOM should be verified once against the real
portal (see tests/test_cppp_parse.py for the offline parser check). Treat any
selector here as the first thing to re-check if a live run returns 0 rows.
"""

from __future__ import annotations

import io
import logging
import re
from typing import Optional
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from .base import PoliteSession, Tender

logger = logging.getLogger(__name__)

CPPP_BASE = "https://eprocure.gov.in/eprocure"

# GePNIC component that renders the public "Latest Active Tenders" table.
LATEST_ACTIVE = "?page=FrontEndLatestActiveTenders&service=page"

# Header labels we try to map, lowercased and stripped of punctuation.
_COLUMN_ALIASES = {
    "published": ("epublished date", "e published date", "published date"),
    "closing": ("bid submission closing date", "closing date", "submission closing"),
    "opening": ("tender opening date", "opening date"),
    "title": ("title and ref no tender id", "title and refno tenderid", "title"),
    "organisation": ("organisation chain", "organization chain", "organisation"),
}

_REF_IN_BRACKETS = re.compile(r"\[([^\[\]]+)\]\s*$")
_WS = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WS.sub(" ", (text or "").replace("\xa0", " ")).strip()


def _norm_header(text: str) -> str:
    return _WS.sub(" ", re.sub(r"[^a-z0-9 ]", "", (text or "").lower())).strip()


class CPPPAdapter:
    def __init__(
        self,
        *,
        base_url: str = CPPP_BASE,
        source_name: str = "CPPP",
        state: str = "",
        session: Optional[PoliteSession] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.source_name = source_name
        self.state = state
        self.http = session or PoliteSession()

    # ---- listing -------------------------------------------------------

    def _app_url(self, suffix: str) -> str:
        return f"{self.base_url}/app{suffix}"

    def fetch_latest_active(self, max_pages: int = 1) -> list[Tender]:
        """Fetch and parse the Latest Active Tenders listing.

        Follows GePNIC's in-session pagination up to ``max_pages``. Returns a
        flat list of normalised :class:`Tender` objects (metadata only — call
        :meth:`enrich_with_documents` to add document text).
        """
        tenders: list[Tender] = []
        next_url: Optional[str] = self._app_url(LATEST_ACTIVE)
        seen_urls: set[str] = set()

        for page_no in range(1, max_pages + 1):
            if not next_url or next_url in seen_urls:
                break
            seen_urls.add(next_url)
            logger.info("Fetching CPPP listing page %s: %s", page_no, next_url)
            resp = self.http.get(next_url)
            soup = BeautifulSoup(resp.text, "lxml")

            page_tenders = self._parse_listing(soup)
            logger.info("Parsed %s tenders from page %s", len(page_tenders), page_no)
            tenders.extend(page_tenders)

            next_url = self._find_next_page(soup)

        return tenders

    def _parse_listing(self, soup: BeautifulSoup) -> list[Tender]:
        table = self._locate_listing_table(soup)
        if table is None:
            logger.warning("No listing table found — DOM may have changed.")
            return []

        rows = table.find_all("tr")
        if not rows:
            return []

        col_index = self._map_columns(rows[0])
        tenders: list[Tender] = []

        for tr in rows[1:]:
            cells = tr.find_all("td")
            if len(cells) < 2:
                continue  # spacer / pagination row
            # Skip rows that are clearly not data (e.g. a single "No records").
            if len(cells) < max(col_index.values(), default=0) + 1:
                continue

            title_cell = cells[col_index["title"]] if "title" in col_index else cells[-2]
            title, detail_url, tender_id = self._parse_title_cell(title_cell)
            if not title:
                continue

            def cell(name: str) -> str:
                idx = col_index.get(name)
                return _clean(cells[idx].get_text(" ")) if idx is not None else ""

            org = cell("organisation").replace("||", " > ")

            tenders.append(
                Tender(
                    source=self.source_name,
                    state=self.state,
                    title=title,
                    tender_id=tender_id,
                    tender_url=detail_url or self._app_url(LATEST_ACTIVE),
                    organisation=org,
                    published_date=cell("published"),
                    closing_date=cell("closing"),
                    opening_date=cell("opening"),
                )
            )

        return tenders

    def _locate_listing_table(self, soup: BeautifulSoup):
        # GePNIC's results table carries class "list_table"; fall back to the
        # table with the most rows so a class rename doesn't break us.
        table = soup.find("table", class_="list_table")
        if table is not None:
            return table
        candidates = soup.find_all("table")
        if not candidates:
            return None
        return max(candidates, key=lambda t: len(t.find_all("tr")))

    def _map_columns(self, header_row) -> dict[str, int]:
        headers = [_norm_header(td.get_text(" ")) for td in header_row.find_all(["td", "th"])]
        mapping: dict[str, int] = {}
        for key, aliases in _COLUMN_ALIASES.items():
            for idx, htext in enumerate(headers):
                if any(alias in htext for alias in aliases):
                    mapping[key] = idx
                    break
        # Positional fallback for the canonical 6-column layout when headers
        # are missing or unrecognised.
        if not mapping and len(headers) >= 6:
            mapping = {"published": 1, "closing": 2, "opening": 3, "title": 4, "organisation": 5}
        return mapping

    def _parse_title_cell(self, cell) -> tuple[str, str, str]:
        anchor = cell.find("a")
        raw = _clean(cell.get_text(" "))
        tender_id = ""
        m = _REF_IN_BRACKETS.search(raw)
        if m:
            tender_id = _clean(m.group(1))
        if anchor is not None:
            title = _clean(anchor.get_text(" ")) or raw
            href = anchor.get("href", "")
            detail_url = urljoin(self._app_url("/"), href) if href else ""
        else:
            title = _REF_IN_BRACKETS.sub("", raw).strip()
            detail_url = ""
        return title, detail_url, tender_id

    def _find_next_page(self, soup: BeautifulSoup) -> Optional[str]:
        # GePNIC pagination anchors carry pageNo / a "Next" label. Prefer an
        # explicit Next link; a numbered page link (including the current one)
        # is only a last resort and dedup in fetch_latest_active guards loops.
        fallback: Optional[str] = None
        for a in soup.find_all("a"):
            label = _clean(a.get_text(" ")).lower()
            href = a.get("href", "")
            if not href:
                continue
            if label in {"next", ">", ">>"}:
                return urljoin(self._app_url("/"), href)
            if fallback is None and "pageno=" in href.lower():
                fallback = urljoin(self._app_url("/"), href)
        return fallback

    # ---- documents -----------------------------------------------------

    def enrich_with_documents(
        self,
        tender: Tender,
        *,
        download: bool = True,
        max_docs: int = 5,
    ) -> Tender:
        """Visit a tender's detail page (same session), collect document links,
        and — if ``download`` — pull PDFs and extract text into ``raw_text``.

        The extracted text is what the spec matcher scores against, so this is
        the step that turns a listing row into something matchable.
        """
        if not tender.tender_url:
            return tender
        try:
            resp = self.http.get(tender.tender_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Detail fetch failed for %s: %s", tender.tender_id, exc)
            return tender

        soup = BeautifulSoup(resp.text, "lxml")
        doc_urls = self._collect_document_urls(soup)
        tender.document_urls = doc_urls[:max_docs]

        # The detail page body is itself useful matcher input (it lists the
        # tender title, work description and NIC metadata) even before PDFs.
        detail_text = _clean(soup.get_text(" "))

        pdf_texts: list[str] = []
        if download:
            for url in tender.document_urls:
                text = self._download_and_extract(url)
                if text:
                    pdf_texts.append(text)

        tender.raw_text = "\n\n".join([detail_text, *pdf_texts]).strip()
        return tender

    def _collect_document_urls(self, soup: BeautifulSoup) -> list[str]:
        urls: list[str] = []
        for a in soup.find_all("a"):
            href = a.get("href", "")
            if not href:
                continue
            low = href.lower()
            label = _clean(a.get_text(" ")).lower()
            looks_like_doc = (
                low.endswith(".pdf")
                or "download" in low
                or "resources/" in low
                or "docdownload" in low
                or any(k in label for k in ("nit", "boq", "tender document", "download"))
            )
            if looks_like_doc:
                urls.append(urljoin(self._app_url("/"), href))
        # de-dup, preserve order
        return list(dict.fromkeys(urls))

    def _download_and_extract(self, url: str) -> str:
        try:
            resp = self.http.get(url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Doc download failed %s: %s", url, exc)
            return ""
        content_type = resp.headers.get("Content-Type", "").lower()
        if "pdf" not in content_type and not url.lower().endswith(".pdf"):
            return ""
        try:
            from pypdf import PdfReader  # local import: keeps base deps light

            reader = PdfReader(io.BytesIO(resp.content))
            pages = []
            for page in reader.pages[:20]:  # mirror app.CONFIG.max_pdf_pages
                try:
                    pages.append(page.extract_text() or "")
                except Exception:  # noqa: BLE001
                    continue
            return _clean("\n".join(pages))
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF parse failed %s: %s", url, exc)
            return ""
