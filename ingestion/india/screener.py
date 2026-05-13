"""screener.in scraper — financial ratios, peer comparison, and shareholding data.

Scrapes public pages on screener.in for detailed fundamentals.
Respects robots.txt and rate-limits to 1 request per second via the cache layer.

Usage note: This module is for personal portfolio research only. Production
use would require screener.in's licensed API (screener.in/api/) or other
licensed data feeds. We respect robots.txt and rate-limit aggressively.

URL pattern: screener.in URLs use the bare NSE ticker (no suffix).
  - entity_id "IN-NSE:RELIANCE" → URL https://www.screener.in/company/RELIANCE/
  - Tickers with .NS / .BO suffixes are stripped automatically.
"""

from __future__ import annotations

import logging
import re
from datetime import UTC, datetime
from typing import Any

from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel

from ingestion.cache import CachedHTTPClient

logger = logging.getLogger(__name__)

SCREENER_BASE = "https://www.screener.in/company"

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class YearValue(BaseModel, frozen=True):
    """A single year-value pair from a financial time series."""

    year: str
    value: float | None


class ScreenerFundamentals(BaseModel, frozen=True):
    """Key financial metrics scraped from a screener.in company page."""

    ticker: str
    name: str
    market_cap_cr: float | None = None
    current_price: float | None = None
    pe_ratio: float | None = None
    book_value: float | None = None
    dividend_yield: float | None = None
    roce: float | None = None
    roe: float | None = None
    five_yr_revenue_cagr: float | None = None
    five_yr_profit_cagr: float | None = None
    five_yr_stock_cagr: float | None = None
    debt_to_equity: float | None = None
    interest_coverage: float | None = None
    promoter_holding_pct: float | None = None
    promoter_pledged_pct: float | None = None
    sales_5yr: list[YearValue] = []
    profit_5yr: list[YearValue] = []
    eps_5yr: list[YearValue] = []
    last_updated: str = ""


class PeerEntry(BaseModel, frozen=True):
    """A single row from the screener.in peer comparison table."""

    ticker: str
    name: str
    market_cap: float | None = None
    pe: float | None = None
    roce: float | None = None
    sales_growth_5yr: float | None = None


class QuarterHolding(BaseModel, frozen=True):
    """Shareholding percentages for a single quarter."""

    quarter: str
    promoter_pct: float | None = None
    fii_pct: float | None = None
    dii_pct: float | None = None
    public_pct: float | None = None


class ShareholdingPattern(BaseModel, frozen=True):
    """Quarterly shareholding pattern from screener.in."""

    ticker: str
    quarters: list[QuarterHolding] = []


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'IN-NSE:RELIANCE'.

    Strips .NS / .BO suffixes since screener.in uses bare NSE tickers.
    """
    ticker = entity_id
    if ":" in ticker:
        ticker = ticker.split(":", 1)[1]
    for suffix in (".NS", ".BO"):
        if ticker.upper().endswith(suffix):
            ticker = ticker[: -len(suffix)]
    return ticker.upper()


def _parse_number(text: str | None) -> float | None:
    """Parse a numeric string from screener.in, handling commas and % signs."""
    if not text:
        return None
    cleaned = text.strip().replace(",", "").replace("%", "").replace("₹", "").strip()
    cleaned = re.sub(r"\s+", "", cleaned)
    if not cleaned or cleaned == "--" or cleaned == "-":
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _find_ratio(ratios: dict[str, str], *candidates: str) -> float | None:
    """Find a ratio value from parsed ratios dict using multiple candidate keys."""
    for key in candidates:
        key_lower = key.lower()
        for ratio_key, ratio_val in ratios.items():
            if key_lower in ratio_key.lower():
                val = _parse_number(ratio_val)
                if val is not None:
                    return val
    return None


def _parse_top_ratios(soup: BeautifulSoup) -> dict[str, str]:
    """Parse the top-level financial ratios from the company page.

    Screener.in shows ratios as label-value pairs in list items.
    We look for common patterns: <li> with <span class="name"> + <span class="number">,
    or <li> containing a label followed by a value.
    """
    ratios: dict[str, str] = {}

    # Strategy 1: Look for the ratios list (id="top-ratios" or class="company-ratios")
    containers = soup.find_all(["ul", "div"], id=lambda x: x and "ratio" in x.lower())
    if not containers:
        containers = soup.find_all(
            ["ul", "div"], class_=lambda x: x and isinstance(x, str) and "ratio" in x.lower()
        )

    for container in containers:
        for li in container.find_all("li"):
            _extract_ratio_from_li(li, ratios)

    # Strategy 2: Fallback — scan all <li> elements with name/number spans
    if not ratios:
        for li in soup.find_all("li"):
            name_span = li.find("span", class_="name")
            num_span = li.find("span", class_="number")
            if name_span and num_span:
                label = name_span.get_text(strip=True)
                value = num_span.get_text(strip=True)
                if label:
                    ratios[label] = value

    return ratios


def _extract_ratio_from_li(li: Tag, ratios: dict[str, str]) -> None:
    """Extract a label-value pair from a single <li> element."""
    name_span = li.find("span", class_="name")
    num_span = li.find("span", class_="number")
    if name_span and num_span:
        label = name_span.get_text(strip=True)
        value = num_span.get_text(strip=True)
        if label:
            ratios[label] = value
        return

    # Fallback: try first two spans
    spans = li.find_all("span")
    if len(spans) >= 2:
        label = spans[0].get_text(strip=True)
        value = spans[1].get_text(strip=True)
        if label and _parse_number(value) is not None:
            ratios[label] = value


def _find_section(soup: BeautifulSoup, heading_text: str) -> Tag | None:
    """Find a section by its heading text, then return its parent container."""
    for tag in soup.find_all(["h2", "h3", "h4", "button"]):
        if heading_text.lower() in tag.get_text(strip=True).lower():
            # Walk up to find the section container
            parent = tag.find_parent("section")
            if parent:
                return parent
            parent = tag.find_parent("div")
            if parent:
                return parent
    return None


def _parse_table(container: Tag) -> tuple[list[str], list[list[str]]]:
    """Parse an HTML table within a container into headers and rows.

    Returns (headers, rows) where each row is a list of cell text values.
    """
    table = container.find("table")
    if table is None:
        return [], []

    headers: list[str] = []
    thead = table.find("thead")
    if thead:
        header_row = thead.find("tr")
        if header_row:
            headers = [th.get_text(strip=True) for th in header_row.find_all(["th", "td"])]

    rows: list[list[str]] = []
    tbody = table.find("tbody") or table
    for tr in tbody.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all(["td", "th"])]
        if cells and any(c.strip() for c in cells):
            rows.append(cells)

    return headers, rows


def _parse_financial_table_row(
    section: Tag, row_label: str, limit: int = 5
) -> list[YearValue]:
    """Extract a time series row from a financial table (Profit & Loss, etc.).

    Looks for a row whose first cell contains row_label, then pairs values
    with column headers (year labels).
    """
    headers, rows = _parse_table(section)
    if not headers or not rows:
        return []

    for row in rows:
        if not row:
            continue
        if row_label.lower() in row[0].lower():
            values: list[YearValue] = []
            # Headers[0] is typically the row label column; data starts at [1]
            for i, cell in enumerate(row[1:], start=1):
                year = headers[i] if i < len(headers) else f"Col{i}"
                values.append(YearValue(year=year, value=_parse_number(cell)))
            return values[-limit:]  # last N years

    return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_fundamentals(entity_id: str) -> ScreenerFundamentals:
    """Fetch key financial metrics from screener.in for an Indian company.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE" or just "RELIANCE").
            Tickers with .NS/.BO suffixes are stripped — screener.in uses bare NSE tickers.

    Returns:
        ScreenerFundamentals with available fields populated; missing fields are None.

    Note:
        For personal/portfolio research use only. Production use would require
        screener.in's licensed API or other licensed data feeds.
    """
    ticker = _ticker_from_entity_id(entity_id)
    url = f"{SCREENER_BASE}/{ticker}/"

    async with CachedHTTPClient() as client:
        resp = await client.fetch(url)

    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("Failed to fetch screener page for %s (status=%d)", ticker, resp.status_code)
        return ScreenerFundamentals(
            ticker=ticker, name=ticker, last_updated=datetime.now(UTC).isoformat()
        )

    soup = BeautifulSoup(resp.text, "lxml")

    # Extract company name from <h1> or page title
    name = ticker
    h1 = soup.find("h1")
    if h1:
        name = h1.get_text(strip=True)
    elif soup.title:
        name = soup.title.get_text(strip=True).split(" - ")[0].strip()

    # Parse top ratios
    ratios = _parse_top_ratios(soup)

    # Parse profit & loss section for time series
    pl_section = _find_section(soup, "Profit & Loss") or _find_section(soup, "Income Statement")
    sales_5yr: list[YearValue] = []
    profit_5yr: list[YearValue] = []
    eps_5yr: list[YearValue] = []
    if pl_section:
        sales_5yr = _parse_financial_table_row(pl_section, "Sales", limit=5)
        if not sales_5yr:
            sales_5yr = _parse_financial_table_row(pl_section, "Revenue", limit=5)
        profit_5yr = _parse_financial_table_row(pl_section, "Net Profit", limit=5)
        eps_5yr = _parse_financial_table_row(pl_section, "EPS", limit=5)

    return ScreenerFundamentals(
        ticker=ticker,
        name=name,
        market_cap_cr=_find_ratio(ratios, "Market Cap"),
        current_price=_find_ratio(ratios, "Current Price", "Stock P/E"),
        pe_ratio=_find_ratio(ratios, "Stock P/E", "P/E"),
        book_value=_find_ratio(ratios, "Book Value"),
        dividend_yield=_find_ratio(ratios, "Dividend Yield"),
        roce=_find_ratio(ratios, "ROCE"),
        roe=_find_ratio(ratios, "ROE"),
        five_yr_revenue_cagr=_find_ratio(
            ratios, "Compounded Sales Growth", "Sales Growth", "Revenue CAGR"
        ),
        five_yr_profit_cagr=_find_ratio(
            ratios, "Compounded Profit Growth", "Profit Growth", "Profit CAGR"
        ),
        five_yr_stock_cagr=_find_ratio(ratios, "Stock Price CAGR", "Price CAGR"),
        debt_to_equity=_find_ratio(ratios, "Debt to Equity", "Debt/Equity"),
        interest_coverage=_find_ratio(ratios, "Interest Coverage"),
        promoter_holding_pct=_find_ratio(ratios, "Promoter Holding", "Promoter holding"),
        promoter_pledged_pct=_find_ratio(ratios, "Pledged", "Promoter Pledged"),
        sales_5yr=sales_5yr,
        profit_5yr=profit_5yr,
        eps_5yr=eps_5yr,
        last_updated=datetime.now(UTC).isoformat(),
    )


async def fetch_peers(entity_id: str) -> list[PeerEntry]:
    """Fetch the peer comparison table from screener.in.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").

    Returns:
        List of PeerEntry models from the "Peer Comparison" section.

    Note:
        For personal/portfolio research use only.
    """
    ticker = _ticker_from_entity_id(entity_id)
    url = f"{SCREENER_BASE}/{ticker}/"

    async with CachedHTTPClient() as client:
        resp = await client.fetch(url)

    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("Failed to fetch screener page for peers: %s", ticker)
        return []

    soup = BeautifulSoup(resp.text, "lxml")
    section = _find_section(soup, "Peer Comparison")
    if section is None:
        logger.warning("Peer Comparison section not found for %s", ticker)
        return []

    headers, rows = _parse_table(section)
    if not headers or not rows:
        logger.warning("No peer data found for %s", ticker)
        return []

    # Map column headers to indices
    col_map = _build_column_map(headers)

    peers: list[PeerEntry] = []
    for row in rows:
        if len(row) < 2:
            continue
        name_idx = col_map.get("name", 0)
        peer_name = row[name_idx] if name_idx < len(row) else ""
        if not peer_name:
            continue

        # Extract peer ticker from link if available — fall back to name
        peer_ticker = _sanitize_peer_name(peer_name)

        peers.append(PeerEntry(
            ticker=peer_ticker,
            name=peer_name,
            market_cap=_get_col_value(row, col_map, "market cap", "mcap", "m.cap"),
            pe=_get_col_value(row, col_map, "p/e", "pe"),
            roce=_get_col_value(row, col_map, "roce"),
            sales_growth_5yr=_get_col_value(
                row, col_map, "sales growth", "5yr sales", "sales cagr"
            ),
        ))

    return peers


async def fetch_shareholding_pattern(entity_id: str) -> ShareholdingPattern:
    """Fetch quarterly shareholding pattern from screener.in.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").

    Returns:
        ShareholdingPattern with the last 4 quarters of data.

    Note:
        For personal/portfolio research use only.
    """
    ticker = _ticker_from_entity_id(entity_id)
    url = f"{SCREENER_BASE}/{ticker}/"

    async with CachedHTTPClient() as client:
        resp = await client.fetch(url)

    if resp.status_code == 0 or not resp.text.strip():
        logger.warning("Failed to fetch screener page for shareholding: %s", ticker)
        return ShareholdingPattern(ticker=ticker)

    soup = BeautifulSoup(resp.text, "lxml")
    section = _find_section(soup, "Shareholding Pattern")
    if section is None:
        logger.warning("Shareholding Pattern section not found for %s", ticker)
        return ShareholdingPattern(ticker=ticker)

    headers, rows = _parse_table(section)
    if not headers or not rows:
        logger.warning("No shareholding data found for %s", ticker)
        return ShareholdingPattern(ticker=ticker)

    # Headers are quarter labels (e.g. "Dec 2024", "Sep 2024", ...)
    # Rows are categories: Promoters, FIIs, DIIs, Public, etc.
    quarter_labels = [h for h in headers[1:] if h.strip()]  # skip first (row label) column

    # Build per-category lookup: category → list of values
    category_values: dict[str, list[float | None]] = {}
    for row in rows:
        if not row:
            continue
        label = row[0].lower().strip()
        values = [_parse_number(c) for c in row[1:]]
        category_values[label] = values

    quarters: list[QuarterHolding] = []
    for i, q_label in enumerate(quarter_labels[:4]):
        quarters.append(QuarterHolding(
            quarter=q_label,
            promoter_pct=_get_category_value(category_values, i, "promoter"),
            fii_pct=_get_category_value(category_values, i, "fii", "foreign"),
            dii_pct=_get_category_value(category_values, i, "dii", "domestic"),
            public_pct=_get_category_value(category_values, i, "public", "retail"),
        ))

    return ShareholdingPattern(ticker=ticker, quarters=quarters)


# ---------------------------------------------------------------------------
# Internal helpers for peer / shareholding parsing
# ---------------------------------------------------------------------------


def _build_column_map(headers: list[str]) -> dict[str, int]:
    """Build a lowercase-to-index mapping from table headers."""
    result: dict[str, int] = {}
    for i, h in enumerate(headers):
        h_lower = h.lower().strip()
        if not h_lower:
            continue
        # Map several names to the same index
        if any(kw in h_lower for kw in ("name", "company", "s.no")):
            result["name"] = i
        if any(kw in h_lower for kw in ("market cap", "mcap", "m.cap", "mkt cap")):
            result["market cap"] = i
        if any(kw in h_lower for kw in ("p/e", " pe")):
            result["p/e"] = i
        if h_lower == "pe":
            result["p/e"] = i
        if "roce" in h_lower:
            result["roce"] = i
        if any(kw in h_lower for kw in ("sales growth", "sales cagr", "5yr sales")):
            result["sales growth"] = i
    return result


def _get_col_value(
    row: list[str], col_map: dict[str, int], *candidates: str
) -> float | None:
    """Get a parsed numeric value from a row using column map candidates."""
    for cand in candidates:
        idx = col_map.get(cand)
        if idx is not None and idx < len(row):
            val = _parse_number(row[idx])
            if val is not None:
                return val
    return None


def _sanitize_peer_name(name: str) -> str:
    """Create a ticker-like identifier from a peer company name."""
    # Remove common suffixes
    cleaned = name.strip()
    for suffix in (" Ltd.", " Ltd", " Limited", " Inc.", " Inc"):
        if cleaned.endswith(suffix):
            cleaned = cleaned[: -len(suffix)]
    return cleaned.strip()


def _get_category_value(
    categories: dict[str, list[float | None]],
    index: int,
    *keywords: str,
) -> float | None:
    """Find a category row by keyword and return the value at the given index."""
    for cat_label, values in categories.items():
        for kw in keywords:
            if kw in cat_label:
                if index < len(values):
                    return values[index]
    return None
