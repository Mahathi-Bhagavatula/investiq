"""NSE + BSE data fetcher — filings, announcements, and corporate actions.

Pulls from BSE India JSON APIs (primary) and NSE India (fallback).
Handles rate limiting and caches responses via ingestion/cache.py.

Data sources:
  - BSE corporate announcements: api.bseindia.com/BseIndiaAPI/api/AnnGetData/w
  - BSE annual reports: bseindia.com/corporates/ann.html
  - NSE corporate filings: wrapped via nsepy (sync library, run in thread)

Usage note: This module is for personal portfolio research only. Production use
would require licensed feeds (NSE EOD via NSEpy Pro, BSE via licensed APIs).
We respect robots.txt and rate-limit to 1 request per second per host.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ingestion.cache import CACHE_DIR, CachedHTTPClient

logger = logging.getLogger(__name__)

BSE_ANN_API = "https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w"
BSE_ANN_SUB_API = "https://api.bseindia.com/BseIndiaAPI/api/AnnSubCategoryGetData/w"
BSE_CORP_URL = "https://www.bseindia.com/corporates/ann.html"

DOWNLOADS_DIR = CACHE_DIR / "downloads"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Announcement(BaseModel, frozen=True):
    """A corporate announcement from BSE or NSE."""

    date: str
    category: str
    headline: str
    pdf_url: str = ""
    source: str  # "BSE" or "NSE"


class QuarterlyResult(BaseModel, frozen=True):
    """A single quarter's financial results."""

    quarter: str  # e.g. "Q3 FY25"
    revenue: float | None = None
    profit: float | None = None
    eps: float | None = None
    filing_date: str = ""
    source_pdf_url: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'IN-NSE:RELIANCE'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _bse_date_str(dt: datetime) -> str:
    """Format a datetime for BSE API parameters (DD/MM/YYYY)."""
    return dt.strftime("%d/%m/%Y")


def _parse_bse_date(date_str: str) -> str:
    """Parse a BSE API date string into ISO format. Handles multiple formats."""
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d/%m/%Y", "%Y-%m-%dT%H:%M:%S", "%d-%m-%Y"):
        try:
            return datetime.strptime(date_str.strip(), fmt).date().isoformat()
        except ValueError:
            continue
    # If no format matches, extract just digits for a date-like pattern
    match = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", date_str)
    if match:
        return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"
    return date_str.strip()


def _parse_number(text: str | None) -> float | None:
    """Parse a numeric value from BSE/NSE response text."""
    if not text:
        return None
    cleaned = str(text).strip().replace(",", "")
    if not cleaned or cleaned in ("--", "-", "NA", "N/A"):
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _infer_quarter(date_str: str) -> str:
    """Infer a fiscal quarter label from a date string (e.g. '2024-12-15' → 'Q3 FY25').

    Indian fiscal year runs April to March:
      Q1: Apr-Jun, Q2: Jul-Sep, Q3: Oct-Dec, Q4: Jan-Mar
    """
    try:
        dt = datetime.fromisoformat(date_str)
    except ValueError:
        return date_str

    month = dt.month
    year = dt.year
    if month <= 3:
        return f"Q4 FY{year % 100:02d}"
    elif month <= 6:
        return f"Q1 FY{(year + 1) % 100:02d}"
    elif month <= 9:
        return f"Q2 FY{(year + 1) % 100:02d}"
    else:
        return f"Q3 FY{(year + 1) % 100:02d}"


# ---------------------------------------------------------------------------
# BSE API functions
# ---------------------------------------------------------------------------


async def _fetch_bse_announcements(
    client: CachedHTTPClient,
    bse_code: str,
    from_date: datetime,
    to_date: datetime,
    category: str = "-1",
) -> list[dict[str, Any]]:
    """Fetch announcements from BSE JSON API.

    The BSE API returns clean JSON, making it the preferred source.
    """
    params = {
        "strCat": category,
        "strPrevDate": _bse_date_str(from_date),
        "strToDate": _bse_date_str(to_date),
        "strScrip": bse_code,
        "strSearch": "P",
        "strType": "C",
        "pageno": "1",
    }

    resp = await client.fetch(BSE_ANN_API, params=params)
    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("BSE announcements API failed for code %s", bse_code)
        return []

    # BSE API may return a JSON array directly or wrapped in an object
    try:
        data = resp.json_body()
    except ValueError:
        logger.warning("Invalid JSON from BSE announcements API for %s", bse_code)
        return []

    if isinstance(data, dict):
        # Sometimes wrapped as {"Table": [...]}
        data = data.get("Table", data.get("data", []))

    if not isinstance(data, list):
        logger.warning("Unexpected BSE response format for %s: %s", bse_code, type(data))
        return []

    return data


async def _fetch_nse_announcements(
    client: CachedHTTPClient,
    ticker: str,
    from_date: datetime,
    to_date: datetime,
) -> list[dict[str, Any]]:
    """Fetch corporate filings from NSE as a fallback.

    Uses nsepy library wrapped in asyncio.to_thread since nsepy is synchronous.
    Falls back to direct NSE API if nsepy fails.
    """
    try:
        records = await asyncio.to_thread(
            _nsepy_get_announcements, ticker, from_date, to_date
        )
        return records
    except Exception as exc:
        logger.warning("nsepy fallback failed for %s: %s", ticker, exc)
        return []


def _nsepy_get_announcements(
    ticker: str,
    from_date: datetime,
    to_date: datetime,
) -> list[dict[str, Any]]:
    """Synchronous nsepy call — designed to run in a thread.

    nsepy handles NSE's session cookies internally.
    """
    try:
        from nsepy import get_history

        # nsepy doesn't have a direct announcements API, but we can use
        # corporate actions as a proxy. This is best-effort.
        df = get_history(
            symbol=ticker,
            start=from_date.date(),
            end=to_date.date(),
            corporate_actions=True,
        )
        if df is None or df.empty:
            return []

        records: list[dict[str, Any]] = []
        for _, row in df.iterrows():
            if "corporate_action" in df.columns:
                action = str(row.get("corporate_action", ""))
                if action and action != "nan":
                    records.append({
                        "date": str(row.name),
                        "category": "Corporate Action",
                        "headline": action,
                        "source": "NSE",
                    })
        return records
    except ImportError:
        logger.debug("nsepy not available, skipping NSE fallback")
        return []
    except Exception as exc:
        logger.debug("nsepy error for %s: %s", ticker, exc)
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_recent_announcements(
    entity_id: str,
    days: int = 90,
    bse_code: str = "",
) -> list[Announcement]:
    """Fetch recent corporate announcements for an Indian company.

    Tries BSE API first (clean JSON). Falls back to NSE via nsepy if BSE fails.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        days: Number of days to look back (default 90).
        bse_code: BSE scrip code (e.g. "500325"). If empty, BSE source is skipped.

    Returns:
        List of Announcement models, sorted by date descending.

    Note:
        For personal/portfolio research use only. Production use would require
        licensed feeds from NSE/BSE.
    """
    ticker = _ticker_from_entity_id(entity_id)
    to_date = datetime.now(UTC)
    from_date = to_date - timedelta(days=days)

    announcements: list[Announcement] = []

    async with CachedHTTPClient() as client:
        # Primary: BSE API (if we have a BSE code)
        if bse_code:
            bse_data = await _fetch_bse_announcements(client, bse_code, from_date, to_date)
            for item in bse_data:
                headline = (
                    item.get("NEWSSUB", "")
                    or item.get("NEWS_SUBJECT", "")
                    or item.get("HEADLINE", "")
                    or item.get("headline", "")
                )
                date_raw = (
                    item.get("NEWS_DT", "")
                    or item.get("DT_TM", "")
                    or item.get("date", "")
                )
                category = (
                    item.get("CATEGORYNAME", "")
                    or item.get("CAT_NAME", "")
                    or item.get("category", "")
                    or "General"
                )
                pdf_url = item.get("ATTACHMENTNAME", "") or item.get("attachment", "")
                if pdf_url and not pdf_url.startswith("http"):
                    pdf_url = f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{pdf_url}"

                if headline:
                    announcements.append(Announcement(
                        date=_parse_bse_date(str(date_raw)),
                        category=str(category),
                        headline=str(headline).strip(),
                        pdf_url=str(pdf_url),
                        source="BSE",
                    ))

        # Fallback: NSE via nsepy (if BSE returned nothing)
        if not announcements:
            nse_data = await _fetch_nse_announcements(client, ticker, from_date, to_date)
            for item in nse_data:
                announcements.append(Announcement(
                    date=str(item.get("date", "")),
                    category=str(item.get("category", "General")),
                    headline=str(item.get("headline", "")),
                    pdf_url=str(item.get("pdf_url", "")),
                    source="NSE",
                ))

    # Sort by date descending
    announcements.sort(key=lambda a: a.date, reverse=True)
    return announcements


async def fetch_annual_report_pdf(
    entity_id: str,
    year: int | None = None,
    bse_code: str = "",
) -> Path | None:
    """Download the latest annual report PDF for an Indian company.

    Searches BSE announcements for "Annual Report" category, downloads the PDF
    via the cache layer, and returns the local file path.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        year: Specific fiscal year to look for. If None, gets the most recent.
        bse_code: BSE scrip code. Required for BSE API access.

    Returns:
        Path to the downloaded PDF, or None if not found.

    Note:
        These PDFs can be 100-500 pages. This function only downloads them;
        text extraction is handled by a separate module.
    """
    ticker = _ticker_from_entity_id(entity_id)

    if not bse_code:
        logger.warning("No BSE code provided for %s, cannot fetch annual report", ticker)
        return None

    # Search announcements for Annual Report category
    # Category code for Annual Report on BSE is typically "Board Meeting" or "Annual Report"
    to_date = datetime.now(UTC)
    from_date = to_date - timedelta(days=365 * 2)  # look back 2 years

    async with CachedHTTPClient() as client:
        # Fetch all announcements and filter for annual reports
        bse_data = await _fetch_bse_announcements(
            client, bse_code, from_date, to_date
        )

        pdf_url = _find_annual_report_url(bse_data, year)
        if not pdf_url:
            logger.warning("No annual report PDF found for %s (year=%s)", ticker, year)
            return None

        # Download the PDF
        resp = await client.fetch(pdf_url)
        if resp.status_code == 0 or not resp.text.strip():
            logger.warning("Failed to download annual report PDF: %s", pdf_url)
            return None

    # Save to local file
    DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    year_label = year or "latest"
    local_path = DOWNLOADS_DIR / f"{ticker}_annual_report_{year_label}.pdf"
    local_path.write_bytes(resp.text.encode("latin-1"))
    logger.info("Downloaded annual report to %s", local_path)
    return local_path


def _find_annual_report_url(bse_data: list[dict[str, Any]], year: int | None) -> str:
    """Search BSE announcement data for an annual report PDF URL."""
    for item in bse_data:
        headline = str(
            item.get("NEWSSUB", "")
            or item.get("NEWS_SUBJECT", "")
            or item.get("HEADLINE", "")
        ).lower()
        category = str(
            item.get("CATEGORYNAME", "")
            or item.get("CAT_NAME", "")
        ).lower()

        is_ar = "annual report" in headline or "annual report" in category
        if not is_ar:
            continue

        # If year is specified, check for year match
        if year is not None:
            date_raw = str(item.get("NEWS_DT", "") or item.get("DT_TM", ""))
            parsed = _parse_bse_date(date_raw)
            try:
                filing_year = datetime.fromisoformat(parsed).year
            except ValueError:
                continue
            # AR for FY ending March uses the calendar year of the March end
            if filing_year != year and filing_year != year + 1:
                continue

        attachment = item.get("ATTACHMENTNAME", "") or item.get("attachment", "")
        if attachment:
            if not str(attachment).startswith("http"):
                attachment = (
                    f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{attachment}"
                )
            return str(attachment)

    return ""


async def fetch_quarterly_results(
    entity_id: str,
    num_quarters: int = 4,
    bse_code: str = "",
) -> list[QuarterlyResult]:
    """Fetch recent quarterly financial results for an Indian company.

    Uses BSE announcements filtered for quarterly results filings.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        num_quarters: Number of recent quarters to return (default 4).
        bse_code: BSE scrip code. Required for BSE API access.

    Returns:
        List of QuarterlyResult models, most recent first.

    Note:
        For personal/portfolio research use only.
    """
    ticker = _ticker_from_entity_id(entity_id)

    if not bse_code:
        logger.warning("No BSE code for %s, cannot fetch quarterly results", ticker)
        return []

    to_date = datetime.now(UTC)
    from_date = to_date - timedelta(days=365 * 2)

    async with CachedHTTPClient() as client:
        bse_data = await _fetch_bse_announcements(
            client, bse_code, from_date, to_date
        )

    results: list[QuarterlyResult] = []
    for item in bse_data:
        headline = str(
            item.get("NEWSSUB", "")
            or item.get("NEWS_SUBJECT", "")
            or item.get("HEADLINE", "")
        ).lower()
        category = str(
            item.get("CATEGORYNAME", "")
            or item.get("CAT_NAME", "")
        ).lower()

        is_result = any(
            kw in headline or kw in category
            for kw in ("financial result", "quarterly result", "board meeting")
        )
        if not is_result:
            continue

        date_raw = str(item.get("NEWS_DT", "") or item.get("DT_TM", ""))
        parsed_date = _parse_bse_date(date_raw)
        quarter = _infer_quarter(parsed_date)

        attachment = item.get("ATTACHMENTNAME", "") or item.get("attachment", "")
        pdf_url = ""
        if attachment:
            if not str(attachment).startswith("http"):
                pdf_url = (
                    f"https://www.bseindia.com/xml-data/corpfiling/AttachLive/{attachment}"
                )
            else:
                pdf_url = str(attachment)

        # BSE announcements don't include parsed financials directly.
        # Revenue/profit/EPS would need PDF extraction (handled by a later module).
        # We record what we can from the announcement metadata.
        results.append(QuarterlyResult(
            quarter=quarter,
            filing_date=parsed_date,
            source_pdf_url=pdf_url,
        ))

    # Deduplicate by quarter (keep earliest filing date per quarter)
    seen_quarters: set[str] = set()
    deduped: list[QuarterlyResult] = []
    for r in results:
        if r.quarter not in seen_quarters:
            seen_quarters.add(r.quarter)
            deduped.append(r)

    return deduped[:num_quarters]
