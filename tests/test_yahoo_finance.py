"""Tests for ingestion/us/yahoo_finance.py — Yahoo Finance data fetcher."""

from __future__ import annotations

import pytest

from ingestion.us.yahoo_finance import (
    YahooFundamentals,
    YahooPeer,
    _safe_get,
    _ticker_from_entity_id,
    fetch_fundamentals,
    fetch_peers,
)

# ---------------------------------------------------------------------------
# Sample yfinance info fixtures
# ---------------------------------------------------------------------------

SAMPLE_YFINANCE_INFO = {
    "longName": "Apple Inc.",
    "shortName": "Apple",
    "regularMarketPrice": 195.50,
    "currentPrice": 195.50,
    "marketCap": 3050000000000,
    "trailingPE": 31.2,
    "forwardPE": 28.5,
    "pegRatio": 2.1,
    "priceToBook": 48.5,
    "dividendYield": 0.005,
    "trailingEps": 6.27,
    "forwardEps": 6.85,
    "totalRevenue": 385000000000,
    "revenueGrowth": 0.082,
    "profitMargins": 0.26,
    "operatingMargins": 0.30,
    "returnOnEquity": 1.60,
    "debtToEquity": 176.3,
    "freeCashflow": 110000000000,
    "beta": 1.24,
    "fiftyTwoWeekHigh": 199.62,
    "fiftyTwoWeekLow": 164.08,
    "sector": "Technology",
    "industry": "Consumer Electronics",
    "recommendationKey": "buy",
}

SAMPLE_YFINANCE_INFO_MISSING = {
    "longName": "FakeCo Inc.",
    "regularMarketPrice": 10.0,
}


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestTickerFromEntityId:
    def test_full_entity_id(self) -> None:
        assert _ticker_from_entity_id("US:AAPL") == "AAPL"

    def test_bare_ticker(self) -> None:
        assert _ticker_from_entity_id("NVDA") == "NVDA"


class TestSafeGet:
    def test_valid_number(self) -> None:
        assert _safe_get({"key": 42.5}, "key") == 42.5

    def test_string_number(self) -> None:
        assert _safe_get({"key": "42.5"}, "key") == 42.5

    def test_none_value(self) -> None:
        assert _safe_get({"key": None}, "key") is None

    def test_missing_key(self) -> None:
        assert _safe_get({}, "key") is None

    def test_nan(self) -> None:
        assert _safe_get({"key": float("nan")}, "key") is None

    def test_infinity(self) -> None:
        assert _safe_get({"key": float("inf")}, "key") is None

    def test_neg_infinity(self) -> None:
        assert _safe_get({"key": float("-inf")}, "key") is None

    def test_invalid_string(self) -> None:
        assert _safe_get({"key": "not a number"}, "key") is None


# ---------------------------------------------------------------------------
# Integration tests: fetch_fundamentals
# ---------------------------------------------------------------------------


class TestFetchFundamentals:
    async def test_parses_all_fields(self) -> None:
        """Should parse all fundamental fields from yfinance info dict."""
        import ingestion.us.yahoo_finance as mod
        original_sync = mod._yfinance_sync_fundamentals

        def patched_sync(ticker: str) -> dict:
            return SAMPLE_YFINANCE_INFO

        mod._yfinance_sync_fundamentals = patched_sync
        try:
            data = await fetch_fundamentals("US:AAPL")
        finally:
            mod._yfinance_sync_fundamentals = original_sync

        assert data.ticker == "AAPL"
        assert data.name == "Apple Inc."
        assert data.market_cap == 3050000000000
        assert data.current_price == 195.50
        assert data.pe_ratio == 31.2
        assert data.forward_pe == 28.5
        assert data.sector == "Technology"
        assert data.industry == "Consumer Electronics"

    async def test_handles_missing_fields(self) -> None:
        """Should return None for missing optional fields."""
        import ingestion.us.yahoo_finance as mod
        original_sync = mod._yfinance_sync_fundamentals

        def patched_sync(ticker: str) -> dict:
            return SAMPLE_YFINANCE_INFO_MISSING

        mod._yfinance_sync_fundamentals = patched_sync
        try:
            data = await fetch_fundamentals("US:FAKECO")
        finally:
            mod._yfinance_sync_fundamentals = original_sync

        assert data.ticker == "FAKECO"
        assert data.name == "FakeCo Inc."
        assert data.current_price == 10.0
        assert data.pe_ratio is None
        assert data.forward_pe is None
        assert data.sector == ""

    async def test_handles_empty_info(self) -> None:
        """Should return minimal data when yfinance returns empty info."""
        import ingestion.us.yahoo_finance as mod
        original_sync = mod._yfinance_sync_fundamentals

        def patched_sync(ticker: str) -> dict:
            return {}

        mod._yfinance_sync_fundamentals = patched_sync
        try:
            data = await fetch_fundamentals("US:FAKECO")
        finally:
            mod._yfinance_sync_fundamentals = original_sync

        assert data.ticker == "FAKECO"
        assert data.name == "FAKECO"
        assert data.market_cap is None
        assert data.last_updated != ""


# ---------------------------------------------------------------------------
# Integration tests: fetch_peers
# ---------------------------------------------------------------------------


class TestFetchPeers:
    async def test_returns_peers(self) -> None:
        """Should convert yfinance peer data into YahooPeer models."""
        import ingestion.us.yahoo_finance as mod
        original_sync = mod._yfinance_sync_peers

        def patched_sync(ticker: str) -> list:
            return [
                {
                    "ticker": "AAPL",
                    "name": "Apple Inc.",
                    "market_cap": 3050000000000,
                    "pe": 31.2,
                    "recommendation": "buy",
                },
                {
                    "ticker": "MSFT",
                    "name": "Microsoft Corp.",
                    "market_cap": 2800000000000,
                    "pe": 35.0,
                    "recommendation": "buy",
                },
            ]

        mod._yfinance_sync_peers = patched_sync
        try:
            peers = await fetch_peers("US:AAPL")
        finally:
            mod._yfinance_sync_peers = original_sync

        assert len(peers) == 2
        assert all(isinstance(p, YahooPeer) for p in peers)
        assert peers[0].name == "Apple Inc."
        assert peers[1].recommendation == "buy"

    async def test_no_peers_returns_empty(self) -> None:
        """Should return empty list when no peer data available."""
        import ingestion.us.yahoo_finance as mod
        original_sync = mod._yfinance_sync_peers

        def patched_sync(ticker: str) -> list:
            return []

        mod._yfinance_sync_peers = patched_sync
        try:
            peers = await fetch_peers("US:FAKECO")
        finally:
            mod._yfinance_sync_peers = original_sync

        assert peers == []


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_yahoo_fundamentals_frozen(self) -> None:
        data = YahooFundamentals(ticker="AAPL", name="Apple")
        with pytest.raises(Exception):
            data.ticker = "MSFT"  # type: ignore[misc]

    def test_yahoo_fundamentals_defaults(self) -> None:
        data = YahooFundamentals(ticker="AAPL", name="Apple")
        assert data.market_cap is None
        assert data.current_price is None
        assert data.sector == ""
        assert data.industry == ""
        assert data.last_updated == ""

    def test_yahoo_peer_frozen(self) -> None:
        peer = YahooPeer(ticker="MSFT", name="Microsoft")
        with pytest.raises(Exception):
            peer.ticker = "GOOG"  # type: ignore[misc]

    def test_yahoo_peer_defaults(self) -> None:
        peer = YahooPeer(ticker="MSFT", name="Microsoft")
        assert peer.market_cap is None
        assert peer.pe is None
        assert peer.recommendation == ""

    def test_yahoo_fundamentals_serialization(self) -> None:
        data = YahooFundamentals(
            ticker="AAPL",
            name="Apple Inc.",
            market_cap=3050000000000,
            pe_ratio=31.2,
            sector="Technology",
        )
        restored = YahooFundamentals.model_validate(data.model_dump())
        assert restored == data

    def test_yahoo_peer_serialization(self) -> None:
        peer = YahooPeer(
            ticker="AAPL",
            name="Apple Inc.",
            market_cap=3050000000000,
            pe=31.2,
            recommendation="buy",
        )
        restored = YahooPeer.model_validate(peer.model_dump())
        assert restored == peer
