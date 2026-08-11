"""Shared types and HTTP utilities for tender source adapters.

Every source adapter (CPPP, state GePNIC portals, GeM, ...) normalises its
listings into the :class:`Tender` dataclass below, so the rest of the pipeline
(dedupe, document fetch, spec matching) never has to know which portal a
tender came from.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Iterable, Optional

import requests

logger = logging.getLogger(__name__)

# A browser-like UA. Government portals routinely reject the default
# python-requests UA. Keep requests slow and few — these are public but
# shared government systems.
DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class Tender:
    """One normalised tender, portal-agnostic.

    ``tender_id`` is the portal's own reference where available; ``uid`` is a
    stable hash used for deduplication across runs and sources.
    """

    source: str                      # e.g. "CPPP", "MAHATENDERS"
    title: str
    tender_url: str
    tender_id: str = ""              # portal ref / tender id, if parsed
    organisation: str = ""
    state: str = ""
    category: str = ""
    tender_value: str = ""
    emd: str = ""
    published_date: str = ""         # kept as parsed strings; normalise later
    closing_date: str = ""
    opening_date: str = ""
    document_urls: list[str] = field(default_factory=list)
    raw_text: str = ""               # filled in after document fetch/extract
    product_hint: str = ""           # optional pre-tag from keyword screen
    fetched_at: str = ""

    def __post_init__(self) -> None:
        if not self.fetched_at:
            self.fetched_at = datetime.now(timezone.utc).strftime(
                "%Y-%m-%d %H:%M:%S UTC"
            )

    @property
    def uid(self) -> str:
        """Stable dedup key. Prefer the portal ref; fall back to source+url."""
        basis = (self.tender_id or self.tender_url or self.title).strip().lower()
        return hashlib.sha1(f"{self.source}:{basis}".encode()).hexdigest()[:16]

    def to_row(self) -> dict:
        row = asdict(self)
        row["uid"] = self.uid
        row["document_urls"] = " | ".join(self.document_urls)
        return row


class PoliteSession:
    """A ``requests.Session`` with a UA, timeout, retry/backoff and a minimum
    delay between requests. GePNIC portals carry per-session tokens on their
    pagination/detail links, so cookies must persist across calls — hence a
    session rather than bare ``requests.get``.
    """

    def __init__(
        self,
        *,
        min_delay: float = 2.0,
        timeout: float = 30.0,
        max_retries: int = 3,
        headers: Optional[dict] = None,
    ) -> None:
        self.session = requests.Session()
        self.session.headers.update(headers or DEFAULT_HEADERS)
        self.min_delay = min_delay
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_delay:
            time.sleep(self.min_delay - elapsed)

    def get(self, url: str, **kwargs) -> requests.Response:
        kwargs.setdefault("timeout", self.timeout)
        last_exc: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            self._throttle()
            try:
                resp = self.session.get(url, **kwargs)
                self._last_request_ts = time.monotonic()
                if resp.status_code >= 500:
                    raise requests.HTTPError(f"{resp.status_code} for {url}")
                resp.raise_for_status()
                return resp
            except Exception as exc:  # noqa: BLE001 - retry any transient error
                last_exc = exc
                backoff = self.min_delay * (2 ** (attempt - 1))
                logger.warning(
                    "GET failed (attempt %s/%s) for %s: %s — backing off %.1fs",
                    attempt, self.max_retries, url, exc, backoff,
                )
                time.sleep(backoff)
        assert last_exc is not None
        raise last_exc


def screen_by_keywords(
    tenders: Iterable[Tender],
    keyword_groups: dict[str, list[str]],
) -> list[Tender]:
    """Cheap first-pass filter on listing *titles* before the expensive
    document download.

    ``keyword_groups`` maps a product name to its keyword list (e.g. from
    ``products.csv``). A tender whose title matches any keyword is tagged with
    that product in ``product_hint`` and kept. Matching against full document
    text still happens later — this only prunes obviously irrelevant listings.
    """
    import re as _re

    def _kw_matches(keyword: str, haystack: str) -> bool:
        keyword = keyword.strip().lower()
        if not keyword:
            return False
        # Short tokens (ii, ot, fpd, ...) substring-match far too eagerly
        # ("ii" hits "package III"), so require a word boundary for them.
        if len(keyword) <= 3:
            return _re.search(rf"(?<![a-z0-9]){_re.escape(keyword)}(?![a-z0-9])", haystack) is not None
        return keyword in haystack

    kept: list[Tender] = []
    for tender in tenders:
        haystack = f"{tender.title} {tender.category}".lower()
        hits: list[str] = []
        for product, keywords in keyword_groups.items():
            if any(_kw_matches(kw, haystack) for kw in keywords):
                hits.append(product)
        if hits:
            tender.product_hint = "|".join(dict.fromkeys(hits))
            kept.append(tender)
    return kept
