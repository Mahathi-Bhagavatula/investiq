"""SEC EDGAR fetcher — 10-K, 10-Q, and 8-K filings for US-listed companies.

Uses the SEC EDGAR EFTS (full-text search) API for filing lookups and
sec-edgar-downloader for actual document retrieval, wrapped in
asyncio.to_thread since it is synchronous.

Respects SEC's fair access policy: honest User-Agent, max 10 req/sec.

Usage note: This module is for personal portfolio research only. The SEC
EDGAR system is a public resource; we follow their stated usage guidelines
(https://www.sec.gov/os/accessing-edgar-data).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ingestion.cache import CACHE_DIR, CachedHTTPClient

logger = logging.getLogger(__name__)

EDGAR_SUBMISSIONS_URL = "https://efts.sec.gov/LATEST/search-index?q=%22{ticker}%22&dateRange=custom&startdt={start}&enddt={end}&forms={form}"
EDGAR_COMPANY_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
EDGAR_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"

DOWNLOADS_DIR = CACHE_DIR / "downloads" / "sec_filings"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class Filing(BaseModel, frozen=True):
    """A single SEC filing (10-K, 10-Q, or 8-K)."""

    ticker: str
    form_type: str  # "10-K", "10-Q", "8-K"
    filing_date: str
    accession_number: str = ""
    local_path: str = ""  # path on disk if downloaded
    primary_doc_url: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'US:AAPL'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _sec_edgar_sync_download(
    ticker: str,
    form_type: str,
    num_filings: int,
    download_dir: Path,
) -> list[dict[str, Any]]:
    """Synchronous sec-edgar-downloader call — runs in a thread.

    Returns a list of dicts with filing metadata.
    """
    try:
        from sec_edgar_downloader import Downloader

        dl = Downloader("InvestIQ", "investiq@example.com", str(download_dir))
        dl.get(form_type, ticker, limit=num_filings)

        # Scan the download directory for what was actually downloaded
        results: list[dict[str, Any]] = []
        ticker_dir = download_dir / "sec-edgar-filings" / ticker / form_type
        if ticker_dir.exists():
            for filing_dir in sorted(ticker_dir.iterdir(), reverse=True):
                if not filing_dir.is_dir():
                    continue
                accession = filing_dir.name
                # Find the primary document (usually .htm or .txt)
                primary = None
                for f in filing_dir.iterdir():
                    if f.suffix in (".htm", ".html", ".txt") and "full" not in f.name.lower():
                        primary = f
                        break
                if primary is None:
                    for f in filing_dir.iterdir():
                        if f.suffix in (".htm", ".html", ".txt"):
                            primary = f
                            break

                results.append({
                    "accession_number": accession,
                    "local_path": str(primary) if primary else str(filing_dir),
                    "primary_doc_url": (
                        f"https://www.sec.gov/Archives/edgar/data/"
                        f"{accession.replace('-', '')[:10]}/{accession}/{primary.name}"
                        if primary else ""
                    ),
                })
                if len(results) >= num_filings:
                    break

        return results
    except ImportError:
        logger.warning("sec-edgar-downloader not installed, cannot fetch filings")
        return []
    except Exception as exc:
        logger.warning("sec-edgar-downloader error for %s %s: %s", ticker, form_type, exc)
        return []


async def _fetch_filings_via_api(
    client: CachedHTTPClient,
    ticker: str,
    form_types: list[str],
    num_filings: int,
) -> list[Filing]:
    """Fetch filing metadata from SEC EDGAR EFTS API (JSON).

    This is a lighter approach than downloading — just gets metadata.
    """
    filings: list[Filing] = []
    end = datetime.now(UTC).strftime("%Y-%m-%d")
    start = "2020-01-01"

    for form_type in form_types:
        url = (
            f"https://efts.sec.gov/LATEST/search-index"
            f"?q=%22{ticker}%22&forms={form_type}"
            f"&dateRange=custom&startdt={start}&enddt={end}"
        )
        resp = await client.fetch(url)
        if resp.status_code != 200:
            continue

        try:
            data = resp.json_body()
        except ValueError:
            continue

        hits = data.get("hits", {}).get("hits", [])
        for hit in hits[:num_filings]:
            source = hit.get("_source", {})
            filing_date = source.get("file_date", "")
            accession = source.get("accession_no", "")
            doc_url = ""
            if accession:
                clean_acc = accession.replace("-", "")
                doc_url = f"https://www.sec.gov/Archives/edgar/data/{clean_acc[:10]}/{accession}/"

            filings.append(Filing(
                ticker=ticker,
                form_type=form_type,
                filing_date=filing_date,
                accession_number=accession,
                primary_doc_url=doc_url,
            ))

    return filings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_filings(
    entity_id: str,
    form_types: list[str] | None = None,
    num_filings: int = 4,
    download: bool = False,
) -> list[Filing]:
    """Fetch SEC filings for a US-listed company.

    Args:
        entity_id: Canonical entity identifier (e.g. "US:AAPL").
        form_types: List of form types to fetch (default: ["10-K", "10-Q"]).
        num_filings: Number of recent filings per form type (default 4).
        download: If True, download actual filing documents via sec-edgar-downloader.
            If False, only retrieve metadata via EDGAR search API.

    Returns:
        List of Filing models with metadata and optional local paths.

    Note:
        For personal/portfolio research use only. We follow SEC's fair access
        policy (https://www.sec.gov/os/accessing-edgar-data).
    """
    ticker = _ticker_from_entity_id(entity_id)
    if form_types is None:
        form_types = ["10-K", "10-Q"]

    if download:
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
        all_filings: list[Filing] = []
        for form_type in form_types:
            results = await asyncio.to_thread(
                _sec_edgar_sync_download, ticker, form_type, num_filings, DOWNLOADS_DIR
            )
            for r in results:
                all_filings.append(Filing(
                    ticker=ticker,
                    form_type=form_type,
                    filing_date="",  # sec-edgar-downloader doesn't expose dates easily
                    accession_number=r.get("accession_number", ""),
                    local_path=r.get("local_path", ""),
                    primary_doc_url=r.get("primary_doc_url", ""),
                ))
        return all_filings

    # Metadata-only via EDGAR search API
    async with CachedHTTPClient() as client:
        return await _fetch_filings_via_api(client, ticker, form_types, num_filings)
