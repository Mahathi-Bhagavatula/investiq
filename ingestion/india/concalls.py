"""Earnings call transcript fetcher — ResearchBytes, BSE filings, and fallback.

Attempts to locate earnings call transcripts for Indian-listed companies via
a 3-tier strategy:
  1. Primary: scrape researchbytes.com (aggregates AR/concall PDFs).
  2. Fallback: look for concall PDFs in BSE quarterly results filings.
  3. Last resort: return empty list with availability flag set to False,
     signaling that the agent should fall back to management commentary
     from the latest annual report instead.

The "concall_available=False" state is a known, handled condition — not a crash.
The agent treats it as a data-confidence-degrading signal in the brief.

Usage note: This module is for personal portfolio research only. Production
use would require licensed transcript providers (e.g. Verity, Smartkarma).
We respect robots.txt and rate-limit aggressively.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup
from pydantic import BaseModel

from ingestion.cache import CACHE_DIR, CachedHTTPClient

logger = logging.getLogger(__name__)

RESEARCHBYTES_BASE = "https://www.researchbytes.com"
DOWNLOADS_DIR = CACHE_DIR / "downloads" / "concalls"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class ConcallTranscript(BaseModel, frozen=True):
    """An earnings call transcript for a single quarter."""

    quarter: str  # e.g. "Q3 FY25"
    date: str = ""
    source_url: str = ""
    local_pdf_path: str = ""  # path on disk if PDF was downloaded
    extracted_text: str | None = None  # None = not yet extracted
    available: bool = True  # False = transcript could not be found


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'IN-NSE:RELIANCE'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _name_to_search_slug(name: str) -> str:
    """Convert a ticker/name to a search-friendly slug for ResearchBytes."""
    cleaned = name.lower().strip()
    for suffix in (" limited", " ltd.", " ltd", " inc."):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)].strip()
    return re.sub(r"[^a-z0-9]+", "-", cleaned).strip("-")


def _infer_quarter(date_str: str) -> str:
    """Infer fiscal quarter from an ISO date. Indian FY: Apr–Mar."""
    try:
        dt = datetime.fromisoformat(date_str)
    except ValueError:
        return date_str
    month, year = dt.month, dt.year
    if month <= 3:
        return f"Q4 FY{year % 100:02d}"
    elif month <= 6:
        return f"Q1 FY{(year + 1) % 100:02d}"
    elif month <= 9:
        return f"Q2 FY{(year + 1) % 100:02d}"
    else:
        return f"Q3 FY{(year + 1) % 100:02d}"


# ---------------------------------------------------------------------------
# Source 1: ResearchBytes
# ---------------------------------------------------------------------------


async def _fetch_from_researchbytes(
    client: CachedHTTPClient, ticker: str, num_quarters: int
) -> list[ConcallTranscript]:
    """Try to find concall transcripts on researchbytes.com.

    ResearchBytes aggregates AR and concall PDFs for Indian companies.
    The URL pattern is: /company/{ticker}/ or search-based.
    """
    slug = _name_to_search_slug(ticker)

    # Try direct company page
    url = f"{RESEARCHBYTES_BASE}/company/{slug}/"
    resp = await client.fetch(url)

    if resp.status_code != 200 or not resp.text.strip():
        # Try search
        search_url = f"{RESEARCHBYTES_BASE}/search/?q={ticker}"
        resp = await client.fetch(search_url)

    if resp.status_code != 200 or not resp.text.strip():
        logger.info("ResearchBytes: no page found for %s", ticker)
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    return _parse_researchbytes_transcripts(soup, ticker, num_quarters)


def _parse_researchbytes_transcripts(
    soup: BeautifulSoup, ticker: str, limit: int
) -> list[ConcallTranscript]:
    """Parse concall transcript links from a ResearchBytes page."""
    transcripts: list[ConcallTranscript] = []

    # Look for links containing "concall" or "earnings call" or "conference call"
    for link in soup.find_all("a", href=True):
        text = link.get_text(strip=True).lower()
        href = str(link["href"])
        if not any(kw in text for kw in ("concall", "conference call", "earnings call", "con call")):
            continue
        if not href:
            continue
        if not href.startswith("http"):
            href = f"{RESEARCHBYTES_BASE}{href}"

        # Try to extract quarter from text (e.g. "Q3 FY25 Concall Transcript")
        quarter = _extract_quarter_from_text(text)
        date_str = _extract_date_from_text(text)

        transcripts.append(ConcallTranscript(
            quarter=quarter,
            date=date_str,
            source_url=href,
            available=True,
        ))

        if len(transcripts) >= limit:
            break

    return transcripts


def _extract_quarter_from_text(text: str) -> str:
    """Try to extract a quarter label like 'Q3 FY25' from free text."""
    match = re.search(r"(Q[1-4])\s*(FY\s*\d{2,4})", text, re.IGNORECASE)
    if match:
        q = match.group(1).upper()
        fy = match.group(2).upper().replace(" ", "")
        return f"{q} {fy}"
    return "Unknown"


def _extract_date_from_text(text: str) -> str:
    """Try to extract a date from free text."""
    match = re.search(r"(\d{4})-(\d{2})-(\d{2})", text)
    if match:
        return match.group(0)
    # Try "Month Year" pattern
    match = re.search(
        r"(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+(\d{4})",
        text,
        re.IGNORECASE,
    )
    if match:
        month_map = {
            "jan": "01", "feb": "02", "mar": "03", "apr": "04",
            "may": "05", "jun": "06", "jul": "07", "aug": "08",
            "sep": "09", "oct": "10", "nov": "11", "dec": "12",
        }
        month_str = match.group(1)[:3].lower()
        return f"{match.group(2)}-{month_map.get(month_str, '01')}-01"
    return ""


# ---------------------------------------------------------------------------
# Source 2: BSE filings (concall PDFs attached to quarterly results)
# ---------------------------------------------------------------------------


async def _fetch_from_bse_filings(
    client: CachedHTTPClient,
    bse_code: str,
    ticker: str,
    num_quarters: int,
) -> list[ConcallTranscript]:
    """Search BSE quarterly filings for concall transcript PDFs.

    Companies sometimes attach concall transcripts as PDFs alongside their
    quarterly results filings on BSE.
    """
    if not bse_code:
        return []

    from ingestion.india.nse_bse import _fetch_bse_announcements

    to_date = datetime.now(UTC)
    from_date = to_date - timedelta(days=365 * 2)

    bse_data = await _fetch_bse_announcements(client, bse_code, from_date, to_date)

    transcripts: list[ConcallTranscript] = []
    for item in bse_data:
        headline = str(
            item.get("NEWSSUB", "") or item.get("NEWS_SUBJECT", "") or item.get("HEADLINE", "")
        ).lower()
        attachment = item.get("ATTACHMENTNAME", "") or item.get("attachment", "")

        # Look for concall-related keywords in headline or attachment name
        is_concall = any(
            kw in headline or kw in str(attachment).lower()
            for kw in ("concall", "conference call", "earnings call", "con call", "transcript")
        )
        if not is_concall:
            continue

        date_raw = str(item.get("NEWS_DT", "") or item.get("DT_TM", ""))
        from ingestion.india.nse_bse import _parse_bse_date
        parsed_date = _parse_bse_date(date_raw)
        quarter = _infer_quarter(parsed_date)

        pdf_url = ""
        if attachment:
            if not str(attachment).startswith("http"):
                pdf_url = (
                    f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{attachment}"
                )
            else:
                pdf_url = str(attachment)

        transcripts.append(ConcallTranscript(
            quarter=quarter,
            date=parsed_date,
            source_url=pdf_url,
            available=True,
        ))

        if len(transcripts) >= num_quarters:
            break

    return transcripts


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_concalls(
    entity_id: str,
    num_quarters: int = 4,
    bse_code: str = "",
) -> list[ConcallTranscript]:
    """Fetch earnings call transcripts for an Indian company.

    Uses a 3-tier strategy:
      1. ResearchBytes (aggregated concall PDFs)
      2. BSE filings (concall PDFs attached to quarterly results)
      3. Returns empty list with available=False marker if both fail.

    The agent treats "concall_transcripts: unavailable" as a known state,
    not a crash. It degrades gracefully by using management commentary from
    the latest annual report instead.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        num_quarters: Number of recent quarters to fetch (default 4).
        bse_code: BSE scrip code for BSE filings fallback.

    Returns:
        List of ConcallTranscript models. If all sources fail, returns a
        single entry with available=False to signal the known-unavailable state.

    Note:
        For personal/portfolio research use only. Production use would require
        licensed transcript providers (Verity, Smartkarma, etc.).
    """
    ticker = _ticker_from_entity_id(entity_id)

    async with CachedHTTPClient() as client:
        # Tier 1: ResearchBytes
        transcripts = await _fetch_from_researchbytes(client, ticker, num_quarters)
        if transcripts:
            logger.info("Found %d concall transcripts via ResearchBytes for %s", len(transcripts), ticker)
            return transcripts

        # Tier 2: BSE filings
        transcripts = await _fetch_from_bse_filings(client, bse_code, ticker, num_quarters)
        if transcripts:
            logger.info("Found %d concall transcripts via BSE filings for %s", len(transcripts), ticker)
            return transcripts

    # Tier 3: Known-unavailable state
    logger.info(
        "Concall transcripts unavailable for %s — agent will use AR management commentary",
        ticker,
    )
    return [
        ConcallTranscript(
            quarter="N/A",
            date=datetime.now(UTC).date().isoformat(),
            available=False,
        )
    ]
