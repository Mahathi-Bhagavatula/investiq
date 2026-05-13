"""Yahoo Finance data fetcher — fundamentals and peer comparison for US stocks.

Uses the yfinance library (sync), wrapped in asyncio.to_thread for async
compatibility. Also works for Indian tickers via .NS / .BO suffixes.

Cache TTL: 1 hour (via the shared cache layer for any supplemental HTTP calls).
yfinance has its own internal caching.

Usage note: This module is for personal portfolio research only. Yahoo Finance
data is for personal use per Yahoo's TOS.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class YahooFundamentals(BaseModel, frozen=True):
    """Financial metrics from Yahoo Finance — tuned for US equities."""

    ticker: str
    name: str
    market_cap: float | None = None
    current_price: float | None = None
    pe_ratio: float | None = None
    forward_pe: float | None = None
    peg_ratio: float | None = None
    price_to_book: float | None = None
    dividend_yield: float | None = None
    eps_trailing: float | None = None
    eps_forward: float | None = None
    revenue: float | None = None
    revenue_growth: float | None = None
    profit_margin: float | None = None
    operating_margin: float | None = None
    roe: float | None = None
    debt_to_equity: float | None = None
    free_cash_flow: float | None = None
    beta: float | None = None
    fifty_two_week_high: float | None = None
    fifty_two_week_low: float | None = None
    sector: str = ""
    industry: str = ""
    last_updated: str = ""


class YahooPeer(BaseModel, frozen=True):
    """A peer/comparable company from Yahoo Finance recommendations or sector."""

    ticker: str
    name: str
    market_cap: float | None = None
    pe: float | None = None
    recommendation: str = ""  # e.g. "buy", "hold", "sell"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ticker_from_entity_id(entity_id: str) -> str:
    """Extract the bare ticker from an entity_id like 'US:AAPL'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[1]
    return entity_id


def _safe_get(info: dict[str, Any], key: str) -> float | None:
    """Safely extract a numeric value from a yfinance info dict."""
    val = info.get(key)
    if val is None:
        return None
    try:
        result = float(val)
        # yfinance sometimes returns 'Infinity' or 'NaN'
        if result != result or result == float("inf") or result == float("-inf"):
            return None
        return result
    except (ValueError, TypeError):
        return None


def _yfinance_sync_fundamentals(ticker: str) -> dict[str, Any]:
    """Synchronous yfinance call to get fundamentals — runs in a thread."""
    import yfinance as yf

    try:
        t = yf.Ticker(ticker)
        info = t.info
        if isinstance(info, dict) and info.get("regularMarketPrice") is not None:
            return info
    except Exception as exc:
        logger.warning("yfinance fundamentals error for %s: %s", ticker, exc)
    return {}


def _yfinance_sync_peers(ticker: str) -> list[dict[str, Any]]:
    """Synchronous yfinance call to get peer data — runs in a thread.

    Tries recommendations first, then falls back to sector-based peers.
    """
    import yfinance as yf

    peers: list[dict[str, Any]] = []
    try:
        t = yf.Ticker(ticker)

        # Try recommendations_summary or recommendations
        recs = None
        try:
            recs = t.recommendations
        except Exception:
            pass

        if recs is not None and hasattr(recs, "iterrows"):
            for _, row in recs.head(10).iterrows():
                firm = str(row.get("Firm", ""))
                grade = str(row.get("To Grade", row.get("Action", "")))
                if firm:
                    peers.append({
                        "ticker": "",
                        "name": firm,
                        "recommendation": grade,
                    })

        # Try to get sector peers via major_holders or institutional_holders
        info = t.info
        if isinstance(info, dict):
            sector = info.get("sector", "")
            industry = info.get("industry", "")
            if sector and not peers:
                # Return basic info about the company's sector context
                peers.append({
                    "ticker": ticker,
                    "name": info.get("longName", ticker),
                    "market_cap": info.get("marketCap"),
                    "pe": info.get("trailingPE"),
                    "recommendation": info.get("recommendationKey", ""),
                })

    except Exception as exc:
        logger.warning("yfinance peers error for %s: %s", ticker, exc)

    return peers


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def fetch_fundamentals(entity_id: str) -> YahooFundamentals:
    """Fetch financial fundamentals from Yahoo Finance.

    Args:
        entity_id: Canonical entity identifier (e.g. "US:AAPL" or "US:NVDA").
            Also works for Indian tickers — they'll be tried with .NS suffix.

    Returns:
        YahooFundamentals with available fields populated; missing fields are None.

    Note:
        For personal/portfolio research use only. yfinance wraps Yahoo Finance
        which is intended for personal use per Yahoo's TOS.
    """
    ticker = _ticker_from_entity_id(entity_id)

    # Try bare ticker first, then with .NS for Indian stocks
    info = await asyncio.to_thread(_yfinance_sync_fundamentals, ticker)
    if not info and not ticker.endswith((".NS", ".BO")):
        info = await asyncio.to_thread(_yfinance_sync_fundamentals, f"{ticker}.NS")

    if not info:
        logger.warning("No yfinance data for %s", ticker)
        return YahooFundamentals(
            ticker=ticker, name=ticker, last_updated=datetime.now(UTC).isoformat()
        )

    return YahooFundamentals(
        ticker=ticker,
        name=info.get("longName") or info.get("shortName") or ticker,
        market_cap=_safe_get(info, "marketCap"),
        current_price=_safe_get(info, "regularMarketPrice") or _safe_get(info, "currentPrice"),
        pe_ratio=_safe_get(info, "trailingPE"),
        forward_pe=_safe_get(info, "forwardPE"),
        peg_ratio=_safe_get(info, "pegRatio"),
        price_to_book=_safe_get(info, "priceToBook"),
        dividend_yield=_safe_get(info, "dividendYield"),
        eps_trailing=_safe_get(info, "trailingEps"),
        eps_forward=_safe_get(info, "forwardEps"),
        revenue=_safe_get(info, "totalRevenue"),
        revenue_growth=_safe_get(info, "revenueGrowth"),
        profit_margin=_safe_get(info, "profitMargins"),
        operating_margin=_safe_get(info, "operatingMargins"),
        roe=_safe_get(info, "returnOnEquity"),
        debt_to_equity=_safe_get(info, "debtToEquity"),
        free_cash_flow=_safe_get(info, "freeCashflow"),
        beta=_safe_get(info, "beta"),
        fifty_two_week_high=_safe_get(info, "fiftyTwoWeekHigh"),
        fifty_two_week_low=_safe_get(info, "fiftyTwoWeekLow"),
        sector=info.get("sector", ""),
        industry=info.get("industry", ""),
        last_updated=datetime.now(UTC).isoformat(),
    )


async def fetch_peers(entity_id: str) -> list[YahooPeer]:
    """Fetch peer/comparable companies from Yahoo Finance.

    Uses yfinance's recommendations data. Returns analyst recommendations
    rather than direct peer companies (yfinance doesn't expose sector peer
    lists directly in the free tier).

    Args:
        entity_id: Canonical entity identifier (e.g. "US:AAPL").

    Returns:
        List of YahooPeer models.

    Note:
        For personal/portfolio research use only.
    """
    ticker = _ticker_from_entity_id(entity_id)

    raw_peers = await asyncio.to_thread(_yfinance_sync_peers, ticker)
    if not raw_peers:
        logger.info("No peer data from yfinance for %s", ticker)
        return []

    return [
        YahooPeer(
            ticker=p.get("ticker", ""),
            name=p.get("name", ""),
            market_cap=p.get("market_cap"),
            pe=p.get("pe"),
            recommendation=p.get("recommendation", ""),
        )
        for p in raw_peers
    ]
