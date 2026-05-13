"""Ticker resolution — maps user input to canonical entity identifiers.

Supports NSE, BSE, NYSE, and NASDAQ. Handles common aliases and
disambiguates when multiple matches exist (e.g., "Reliance" on NSE vs BSE).
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from pydantic import BaseModel
from rapidfuzz import fuzz, process

from ingestion.cache import CachedHTTPClient

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

NSE_LISTINGS_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"

BSE_LISTINGS_URL = "https://www.bseindia.com/corporates/List_Scrips.html"

_INDIAN_TICKER_PATTERN = re.compile(r"^[A-Z][A-Z0-9&\-]{1,19}$")

_US_TICKER_PATTERN = re.compile(r"^[A-Z]{1,5}$")

FUZZY_MATCH_THRESHOLD = 80

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class EntityInfo(BaseModel, frozen=True):
    """Canonical entity identifier resolved from user input."""

    entity_id: str  # format: {jurisdiction}:{ticker}
    name: str
    jurisdiction: str  # IN-NSE, IN-BSE, US
    primary_exchange: str
    isin: str = ""
    sector: str = ""
    bse_code: str = ""  # BSE scrip code (e.g. "500325" for Reliance)
    alternative_tickers: list[str] = []


# ---------------------------------------------------------------------------
# Listings store
# ---------------------------------------------------------------------------


class ListingsStore:
    """Lazy-loading store of exchange listings from NSE, BSE, and S&P 500."""

    def __init__(self) -> None:
        self._df: pd.DataFrame | None = None
        self._loaded = False

    async def _ensure_loaded(self) -> None:
        """Download and parse listings on first access."""
        if self._loaded:
            return

        frames: list[pd.DataFrame] = []

        async with CachedHTTPClient() as client:
            nse = await self._load_nse_listings(client)
            if nse is not None:
                frames.append(nse)

            bse = await self._load_bse_listings(client)
            if bse is not None:
                frames.append(bse)

            sp500 = await self._load_sp500_listings(client)
            if sp500 is not None:
                frames.append(sp500)

        if frames:
            self._df = pd.concat(frames, ignore_index=True)
        else:
            self._df = pd.DataFrame(
                columns=["ticker", "name", "jurisdiction", "exchange", "isin", "sector"]
            )

        self._loaded = True

    async def _load_nse_listings(self, client: CachedHTTPClient) -> pd.DataFrame | None:
        """Parse NSE equity listings CSV. Note: column names have leading spaces."""
        resp = await client.fetch(NSE_LISTINGS_URL)
        if resp.status_code == 0 or not resp.text.strip():
            logger.warning("Failed to fetch NSE listings")
            return None

        try:
            df = pd.read_csv(io.StringIO(resp.text))
            # NSE CSV has columns with leading spaces like " SYMBOL", " NAME OF COMPANY"
            df.columns = df.columns.str.strip()

            ticker_col = _find_column_name(df.columns, ["SYMBOL"])
            name_col = _find_column_name(df.columns, ["NAME OF COMPANY", "COMPANY NAME", "NAME"])
            isin_col = _find_column_name(df.columns, ["ISIN NUMBER", "ISIN"])

            if ticker_col is None or name_col is None:
                logger.warning("Could not find expected columns in NSE CSV: %s", list(df.columns))
                return None

            result = pd.DataFrame({
                "ticker": df[ticker_col].astype(str).str.strip(),
                "name": df[name_col].astype(str).str.strip(),
                "jurisdiction": "IN-NSE",
                "exchange": "NSE",
                "isin": df[isin_col].astype(str).str.strip() if isin_col else "",
                "sector": "",
            })
            return result
        except Exception as exc:
            logger.warning("Error parsing NSE CSV: %s", exc)
            return None

    async def _load_bse_listings(self, client: CachedHTTPClient) -> pd.DataFrame | None:
        """Scrape BSE listings from HTML table."""
        resp = await client.fetch(BSE_LISTINGS_URL)
        if resp.status_code == 0 or not resp.text.strip():
            logger.warning("Failed to fetch BSE listings")
            return None

        try:
            soup = BeautifulSoup(resp.text, "lxml")

            # Try multiple strategies to find the listings table
            table = None
            for strategy in [
                lambda: soup.find("table", {"id": "ContentPlaceHolder1_lstScrip"}),
                lambda: soup.find("table", class_="mGrid"),
                lambda: soup.find("table", {"id": lambda x: x and "scrip" in x.lower()})
                if True
                else None,
            ]:
                table = strategy()
                if table is not None:
                    break

            # Fallback: find any table with enough rows
            if table is None:
                for t in soup.find_all("table"):
                    if len(t.find_all("tr")) > 10:
                        table = t
                        break

            if table is None:
                logger.warning("Could not find BSE listings table")
                return None

            rows = _parse_html_table(table)
            if not rows:
                return None

            headers = list(rows[0].keys())
            ticker_idx = _find_column(headers, ["scrip code", "security code", "scrip id"])
            name_idx = _find_column(headers, ["scrip name", "security name", "company name"])
            isin_idx = _find_column(headers, ["isin", "isin no"])

            if ticker_idx is None or name_idx is None:
                logger.warning("Could not find expected columns in BSE table: %s", headers)
                return None

            result_rows = []
            for row in rows:
                values = list(row.values())
                result_rows.append({
                    "ticker": str(values[ticker_idx]).strip(),
                    "name": str(values[name_idx]).strip(),
                    "jurisdiction": "IN-BSE",
                    "exchange": "BSE",
                    "isin": str(values[isin_idx]).strip() if isin_idx is not None else "",
                    "sector": "",
                })

            return pd.DataFrame(result_rows)
        except Exception as exc:
            logger.warning("Error parsing BSE HTML: %s", exc)
            return None

    async def _load_sp500_listings(self, client: CachedHTTPClient) -> pd.DataFrame | None:
        """Parse S&P 500 constituents from Wikipedia."""
        url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
        resp = await client.fetch(url)
        if resp.status_code == 0 or not resp.text.strip():
            logger.warning("Failed to fetch S&P 500 listings")
            return None

        try:
            tables = pd.read_html(io.StringIO(resp.text))
            if not tables:
                return None

            df = tables[0]
            ticker_col = _find_column_name(df.columns, ["Symbol", "Ticker"])
            name_col = _find_column_name(df.columns, ["Security", "Company"])
            sector_col = _find_column_name(
                df.columns, ["GICS Sector", "Sector", "GICS Sub-Industry"]
            )

            if ticker_col is None or name_col is None:
                logger.warning("Could not find columns in S&P 500 table: %s", list(df.columns))
                return None

            result = pd.DataFrame({
                "ticker": df[ticker_col].astype(str).str.strip(),
                "name": df[name_col].astype(str).str.strip(),
                "jurisdiction": "US",
                "exchange": "NYSE/NASDAQ",
                "isin": "",
                "sector": df[sector_col].astype(str).str.strip() if sector_col else "",
            })
            return result
        except Exception as exc:
            logger.warning("Error parsing S&P 500 table: %s", exc)
            return None

    async def search_exact(self, ticker: str) -> list[dict[str, Any]]:
        """Exact ticker match against loaded listings."""
        await self._ensure_loaded()
        assert self._df is not None
        matches = self._df[self._df["ticker"].str.upper() == ticker.upper()]
        return matches.to_dict("records")

    async def search_name(self, name: str) -> list[dict[str, Any]]:
        """Substring match against company names, returns top 10."""
        await self._ensure_loaded()
        assert self._df is not None
        mask = self._df["name"].str.contains(name, case=False, na=False)
        return self._df[mask].head(10).to_dict("records")

    async def find_bse_code(self, isin: str) -> str:
        """Look up a BSE scrip code by ISIN. Returns empty string if not found."""
        if not isin:
            return ""
        await self._ensure_loaded()
        assert self._df is not None
        bse_rows = self._df[
            (self._df["jurisdiction"] == "IN-BSE")
            & (self._df["isin"].str.upper() == isin.upper())
        ]
        if not bse_rows.empty:
            return str(bse_rows.iloc[0]["ticker"]).strip()
        return ""

    async def search_fuzzy(self, query: str) -> list[tuple[dict[str, Any], float]]:
        """Fuzzy match using rapidfuzz against company names."""
        await self._ensure_loaded()
        assert self._df is not None

        names = self._df["name"].tolist()
        if not names:
            return []

        matches = process.extract(
            query,
            names,
            scorer=fuzz.WRatio,
            limit=5,
            score_cutoff=FUZZY_MATCH_THRESHOLD,
        )

        results: list[tuple[dict[str, Any], float]] = []
        for _name, score, idx in matches:
            row = self._df.iloc[idx].to_dict()
            results.append((row, score))

        return results


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _parse_html_table(table: Any) -> list[dict[str, str]]:
    """Parse an HTML table element into a list of row dicts."""
    rows_data: list[dict[str, str]] = []
    headers: list[str] = []

    header_row = table.find("tr")
    if header_row:
        headers = [
            th.get_text(strip=True).lower()
            for th in header_row.find_all(["th", "td"])
        ]

    for tr in table.find_all("tr")[1:]:
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if cells and headers and len(cells) == len(headers):
            rows_data.append(dict(zip(headers, cells, strict=True)))

    return rows_data


def _find_column(headers: list[str], candidates: list[str]) -> int | None:
    """Case-insensitive column finder. Returns index or None."""
    for i, h in enumerate(headers):
        h_lower = h.lower().strip()
        for c in candidates:
            if c.lower() in h_lower:
                return i
    return None


def _find_column_name(columns: Any, candidates: list[str]) -> str | None:
    """Find a column name case-insensitively from a list of candidates."""
    for col in columns:
        col_lower = str(col).lower().strip()
        for c in candidates:
            if c.lower() in col_lower:
                return col
    return None


def _listing_row_to_entity(row: dict[str, Any]) -> EntityInfo:
    """Convert a DataFrame row dict to an EntityInfo."""
    jurisdiction = str(row.get("jurisdiction", ""))
    ticker = str(row.get("ticker", ""))
    bse_code = ""
    if jurisdiction == "IN-BSE":
        bse_code = ticker
    return EntityInfo(
        entity_id=f"{jurisdiction}:{ticker}",
        name=str(row.get("name", "")),
        jurisdiction=jurisdiction,
        primary_exchange=str(row.get("exchange", "")),
        isin=str(row.get("isin", "")),
        sector=str(row.get("sector", "")),
        bse_code=bse_code,
    )


def _yfinance_info_to_entity(ticker: str, info: dict[str, Any]) -> EntityInfo:
    """Convert a yfinance info dict to an EntityInfo."""
    exchange = info.get("exchange", "")
    # Determine jurisdiction from exchange or ticker suffix
    if ticker.endswith(".NS"):
        jurisdiction = "IN-NSE"
        clean_ticker = ticker[:-3]
    elif ticker.endswith(".BO"):
        jurisdiction = "IN-BSE"
        clean_ticker = ticker[:-3]
    else:
        jurisdiction = "US"
        clean_ticker = ticker

    return EntityInfo(
        entity_id=f"{jurisdiction}:{clean_ticker}",
        name=info.get("longName") or info.get("shortName") or clean_ticker,
        jurisdiction=jurisdiction,
        primary_exchange=str(exchange),
        isin=info.get("isin", ""),
        sector=info.get("sector", ""),
        alternative_tickers=[ticker] if ticker != clean_ticker else [],
    )


async def _validate_via_yfinance(ticker: str) -> EntityInfo | None:
    """Try to validate a ticker via yfinance. Uses asyncio.to_thread for the sync call."""

    # Try ticker as-is, then with .NS and .BO suffixes for Indian stocks
    suffixes = [""]
    if _INDIAN_TICKER_PATTERN.match(ticker):
        suffixes.extend([".NS", ".BO"])

    for suffix in suffixes:
        full_ticker = ticker + suffix
        try:
            info = await asyncio.to_thread(_yfinance_sync_lookup, full_ticker)
            if info and info.get("regularMarketPrice") is not None:
                return _yfinance_info_to_entity(full_ticker, info)
        except Exception as exc:
            logger.debug("yfinance lookup failed for %s: %s", full_ticker, exc)

    return None


def _yfinance_sync_lookup(ticker: str) -> dict[str, Any] | None:
    """Synchronous yfinance lookup, designed to run in a thread."""
    import yfinance as yf

    try:
        t = yf.Ticker(ticker)
        info = t.info
        if isinstance(info, dict) and info.get("regularMarketPrice") is not None:
            return info
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
# Main lookup function
# ---------------------------------------------------------------------------

# Module-level singleton for the listings store
_store = ListingsStore()


async def lookup_company(query: str) -> EntityInfo | None:
    """Resolve a user query to an EntityInfo using a 3-strategy cascade.

    1. If query matches a ticker regex, validate via yfinance
    2. Exact ticker match, then name substring match against local listings
    3. Fuzzy match via rapidfuzz
    """
    query = query.strip()
    if not query:
        return None

    upper = query.upper()

    # Strategy 1: Ticker-like input → yfinance validation
    if _INDIAN_TICKER_PATTERN.match(upper) or _US_TICKER_PATTERN.match(upper):
        logger.info("Query '%s' looks like a ticker, trying yfinance", query)
        entity = await _validate_via_yfinance(upper)
        if entity is not None:
            return await _enrich_bse_code(entity)

    # Strategy 2: Exact ticker match in listings
    exact = await _store.search_exact(upper)
    if exact:
        logger.info("Exact ticker match found for '%s'", query)
        entity = _listing_row_to_entity(exact[0])
        return await _enrich_bse_code(entity)

    # Strategy 2b: Name substring match
    name_matches = await _store.search_name(query)
    if name_matches:
        logger.info("Name match found for '%s'", query)
        entity = _listing_row_to_entity(name_matches[0])
        return await _enrich_bse_code(entity)

    # Strategy 3: Fuzzy match
    fuzzy = await _store.search_fuzzy(query)
    if fuzzy:
        best_row, best_score = fuzzy[0]
        logger.info("Fuzzy match for '%s': '%s' (score=%.1f)", query, best_row["name"], best_score)
        entity = _listing_row_to_entity(best_row)
        return await _enrich_bse_code(entity)

    logger.warning("No match found for query: '%s'", query)
    return None


async def _enrich_bse_code(entity: EntityInfo) -> EntityInfo:
    """If entity is Indian and missing bse_code, cross-reference via ISIN."""
    if entity.bse_code or not entity.jurisdiction.startswith("IN"):
        return entity
    bse_code = await _store.find_bse_code(entity.isin)
    if bse_code:
        # Rebuild with bse_code since EntityInfo is frozen
        return EntityInfo(**{**entity.model_dump(), "bse_code": bse_code})
    return entity
