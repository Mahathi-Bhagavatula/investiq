"""Tests for ingestion/lookup.py — entity resolution."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from ingestion.lookup import (
    EntityInfo,
    ListingsStore,
    _listing_row_to_entity,
    _yfinance_info_to_entity,
    lookup_company,
)

# ---------------------------------------------------------------------------
# Fixture: sample listings DataFrame
# ---------------------------------------------------------------------------

SAMPLE_LISTINGS = pd.DataFrame([
    {
        "ticker": "TCS",
        "name": "Tata Consultancy Services Limited",
        "jurisdiction": "IN-NSE",
        "exchange": "NSE",
        "isin": "INE467B01029",
        "sector": "",
    },
    {
        "ticker": "RELIANCE",
        "name": "Reliance Industries Limited",
        "jurisdiction": "IN-NSE",
        "exchange": "NSE",
        "isin": "INE002A01018",
        "sector": "",
    },
    {
        "ticker": "HDFCBANK",
        "name": "HDFC Bank Limited",
        "jurisdiction": "IN-NSE",
        "exchange": "NSE",
        "isin": "INE040A01034",
        "sector": "",
    },
    {
        "ticker": "AAPL",
        "name": "Apple Inc.",
        "jurisdiction": "US",
        "exchange": "NYSE/NASDAQ",
        "isin": "",
        "sector": "Information Technology",
    },
    {
        "ticker": "NVDA",
        "name": "NVIDIA Corporation",
        "jurisdiction": "US",
        "exchange": "NYSE/NASDAQ",
        "isin": "",
        "sector": "Information Technology",
    },
    {
        "ticker": "500325",
        "name": "Reliance Industries Ltd",
        "jurisdiction": "IN-BSE",
        "exchange": "BSE",
        "isin": "INE002A01018",
        "sector": "",
    },
])


@pytest.fixture()
def mock_store(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ListingsStore._ensure_loaded to inject the fixture DataFrame."""
    async def _noop(self: ListingsStore) -> None:
        if not self._loaded:
            self._df = SAMPLE_LISTINGS.copy()
            self._loaded = True

    monkeypatch.setattr(ListingsStore, "_ensure_loaded", _noop)


# ---------------------------------------------------------------------------
# EntityInfo model
# ---------------------------------------------------------------------------


class TestEntityInfo:
    def test_frozen(self) -> None:
        entity = EntityInfo(
            entity_id="IN-NSE:TCS",
            name="Tata Consultancy Services",
            jurisdiction="IN-NSE",
            primary_exchange="NSE",
        )
        with pytest.raises(ValidationError):
            entity.name = "Modified"  # type: ignore[misc]

    def test_serialization_roundtrip(self) -> None:
        entity = EntityInfo(
            entity_id="US:AAPL",
            name="Apple Inc.",
            jurisdiction="US",
            primary_exchange="NASDAQ",
            sector="Technology",
        )
        data = entity.model_dump()
        restored = EntityInfo.model_validate(data)
        assert restored == entity


# ---------------------------------------------------------------------------
# _listing_row_to_entity
# ---------------------------------------------------------------------------


class TestListingRowToEntity:
    def test_nse_row(self) -> None:
        row = {
            "ticker": "TCS",
            "name": "Tata Consultancy Services Limited",
            "jurisdiction": "IN-NSE",
            "exchange": "NSE",
            "isin": "INE467B01029",
            "sector": "",
        }
        entity = _listing_row_to_entity(row)
        assert entity.entity_id == "IN-NSE:TCS"
        assert entity.jurisdiction == "IN-NSE"
        assert entity.primary_exchange == "NSE"

    def test_bse_row(self) -> None:
        row = {
            "ticker": "500325",
            "name": "Reliance Industries Ltd",
            "jurisdiction": "IN-BSE",
            "exchange": "BSE",
            "isin": "INE002A01018",
            "sector": "",
        }
        entity = _listing_row_to_entity(row)
        assert entity.entity_id == "IN-BSE:500325"
        assert entity.jurisdiction == "IN-BSE"

    def test_us_row(self) -> None:
        row = {
            "ticker": "AAPL",
            "name": "Apple Inc.",
            "jurisdiction": "US",
            "exchange": "NYSE/NASDAQ",
            "isin": "",
            "sector": "Technology",
        }
        entity = _listing_row_to_entity(row)
        assert entity.entity_id == "US:AAPL"
        assert entity.jurisdiction == "US"


# ---------------------------------------------------------------------------
# _yfinance_info_to_entity
# ---------------------------------------------------------------------------


class TestYfinanceInfoToEntity:
    def test_nse_ticker(self) -> None:
        info: dict[str, Any] = {
            "longName": "Tata Consultancy Services Limited",
            "exchange": "NSI",
            "isin": "INE467B01029",
            "sector": "Technology",
        }
        entity = _yfinance_info_to_entity("TCS.NS", info)
        assert entity.entity_id == "IN-NSE:TCS"
        assert entity.jurisdiction == "IN-NSE"
        assert entity.alternative_tickers == ["TCS.NS"]

    def test_us_ticker(self) -> None:
        info: dict[str, Any] = {
            "longName": "Apple Inc.",
            "exchange": "NMS",
            "sector": "Technology",
        }
        entity = _yfinance_info_to_entity("AAPL", info)
        assert entity.entity_id == "US:AAPL"
        assert entity.alternative_tickers == []


# ---------------------------------------------------------------------------
# Strategy 1: yfinance validation (mocked)
# ---------------------------------------------------------------------------


class TestYfinanceStrategy:
    async def test_valid_ticker_via_yfinance(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """A valid ticker should be resolved via yfinance."""
        mock_info = {
            "regularMarketPrice": 3500.0,
            "longName": "Tata Consultancy Services Limited",
            "exchange": "NSI",
            "isin": "INE467B01029",
            "sector": "Technology",
        }

        async def fake_validate(ticker: str) -> EntityInfo | None:
            if ticker == "TCS":
                return _yfinance_info_to_entity("TCS.NS", mock_info)
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        # Reset the module-level store so it picks up the mock
        import ingestion.lookup as mod
        mod._store = ListingsStore()

        entity = await lookup_company("TCS")
        assert entity is not None
        assert entity.entity_id == "IN-NSE:TCS"

    async def test_invalid_ticker_falls_through(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """An invalid ticker should fall through to listing-based search."""

        async def fake_validate(ticker: str) -> None:
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        import ingestion.lookup as mod
        mod._store = ListingsStore()

        # "AAPL" is in our fixture, so it should match via exact ticker
        entity = await lookup_company("AAPL")
        assert entity is not None
        assert entity.entity_id == "US:AAPL"


# ---------------------------------------------------------------------------
# Strategy 2: Exact + name match
# ---------------------------------------------------------------------------


class TestListingMatch:
    async def test_exact_ticker_match(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """Exact ticker match in listings should return the entity."""

        async def fake_validate(ticker: str) -> None:
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        import ingestion.lookup as mod
        mod._store = ListingsStore()

        entity = await lookup_company("RELIANCE")
        assert entity is not None
        assert "Reliance" in entity.name

    async def test_name_substring_match(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """Name substring match should resolve the company."""

        async def fake_validate(ticker: str) -> None:
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        import ingestion.lookup as mod
        mod._store = ListingsStore()

        entity = await lookup_company("Tata Consultancy")
        assert entity is not None
        assert entity.entity_id == "IN-NSE:TCS"


# ---------------------------------------------------------------------------
# Strategy 3: Fuzzy match
# ---------------------------------------------------------------------------


class TestFuzzyMatch:
    async def test_fuzzy_match(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """Fuzzy matching should find close name matches."""

        async def fake_validate(ticker: str) -> None:
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        import ingestion.lookup as mod
        mod._store = ListingsStore()

        entity = await lookup_company("Reliance Industres")  # note: typo
        assert entity is not None
        assert "Reliance" in entity.name


# ---------------------------------------------------------------------------
# No match
# ---------------------------------------------------------------------------


class TestNoMatch:
    async def test_no_match_returns_none(
        self, monkeypatch: pytest.MonkeyPatch, mock_store: None
    ) -> None:
        """A completely unrecognizable query should return None."""

        async def fake_validate(ticker: str) -> None:
            return None

        monkeypatch.setattr("ingestion.lookup._validate_via_yfinance", fake_validate)

        import ingestion.lookup as mod
        mod._store = ListingsStore()

        entity = await lookup_company("XYZ Totally Fake Corp 999")
        assert entity is None
