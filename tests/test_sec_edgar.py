"""Tests for ingestion/us/sec_edgar.py — SEC EDGAR filing fetcher."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import CachedHTTPClient
from ingestion.us.sec_edgar import (
    Filing,
    _ticker_from_entity_id,
    fetch_filings,
)

# ---------------------------------------------------------------------------
# Sample EDGAR API fixtures
# ---------------------------------------------------------------------------

SAMPLE_EDGAR_RESPONSE = json.dumps({
    "hits": {
        "hits": [
            {
                "_source": {
                    "file_date": "2024-10-30",
                    "accession_no": "0000320193-24-000123",
                    "form_type": "10-K",
                },
            },
            {
                "_source": {
                    "file_date": "2024-07-31",
                    "accession_no": "0000320193-24-000098",
                    "form_type": "10-K",
                },
            },
        ],
    },
})

SAMPLE_EDGAR_10Q = json.dumps({
    "hits": {
        "hits": [
            {
                "_source": {
                    "file_date": "2024-11-15",
                    "accession_no": "0000320193-24-000150",
                    "form_type": "10-Q",
                },
            },
        ],
    },
})

EMPTY_EDGAR_RESPONSE = json.dumps({"hits": {"hits": []}})


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestTickerFromEntityId:
    def test_full_entity_id(self) -> None:
        assert _ticker_from_entity_id("US:AAPL") == "AAPL"

    def test_bare_ticker(self) -> None:
        assert _ticker_from_entity_id("TSLA") == "TSLA"


# ---------------------------------------------------------------------------
# Integration tests: fetch_filings (metadata-only mode)
# ---------------------------------------------------------------------------


class TestFetchFilings:
    @respx.mock
    async def test_fetches_10k_filings(self, tmp_path: Path) -> None:
        """Should parse 10-K filing metadata from EDGAR API."""
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            return_value=httpx.Response(200, text=SAMPLE_EDGAR_RESPONSE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            filings = await fetch_filings("US:AAPL", form_types=["10-K"], num_filings=4)
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(filings) == 2
        assert all(isinstance(f, Filing) for f in filings)
        assert filings[0].form_type == "10-K"
        assert filings[0].filing_date == "2024-10-30"
        assert filings[0].accession_number == "0000320193-24-000123"
        assert filings[0].ticker == "AAPL"

    @respx.mock
    async def test_fetches_multiple_form_types(self, tmp_path: Path) -> None:
        """Should fetch both 10-K and 10-Q filings."""
        # Match on forms parameter
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            side_effect=[
                httpx.Response(200, text=SAMPLE_EDGAR_RESPONSE),
                httpx.Response(200, text=SAMPLE_EDGAR_10Q),
            ]
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            filings = await fetch_filings("US:AAPL", form_types=["10-K", "10-Q"])
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(filings) == 3
        form_types = {f.form_type for f in filings}
        assert "10-K" in form_types
        assert "10-Q" in form_types

    @respx.mock
    async def test_empty_results(self, tmp_path: Path) -> None:
        """Should return empty list when no filings found."""
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            return_value=httpx.Response(200, text=EMPTY_EDGAR_RESPONSE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            filings = await fetch_filings("US:FAKECO", form_types=["10-K"])
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert filings == []

    @respx.mock
    async def test_api_error_returns_empty(self, tmp_path: Path) -> None:
        """Should return empty list on API error."""
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            return_value=httpx.Response(500, text="Internal Server Error")
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            filings = await fetch_filings("US:AAPL", form_types=["10-K"])
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert filings == []

    @respx.mock
    async def test_default_form_types(self, tmp_path: Path) -> None:
        """Default form_types should be 10-K and 10-Q."""
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            return_value=httpx.Response(200, text=EMPTY_EDGAR_RESPONSE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            # Should not raise with default form_types
            filings = await fetch_filings("US:AAPL")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        # Called twice (10-K, 10-Q) even though both return empty
        assert filings == []

    @respx.mock
    async def test_primary_doc_url_constructed(self, tmp_path: Path) -> None:
        """Filings with accession numbers should have primary doc URLs."""
        respx.get("https://efts.sec.gov/LATEST/search-index").mock(
            return_value=httpx.Response(200, text=SAMPLE_EDGAR_RESPONSE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["efts.sec.gov"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            filings = await fetch_filings("US:AAPL", form_types=["10-K"])
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        for f in filings:
            assert f.primary_doc_url.startswith("https://www.sec.gov/")
            assert f.accession_number in f.primary_doc_url


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_filing_frozen(self) -> None:
        f = Filing(ticker="AAPL", form_type="10-K", filing_date="2024-10-30")
        with pytest.raises(Exception):
            f.ticker = "TSLA"  # type: ignore[misc]

    def test_filing_defaults(self) -> None:
        f = Filing(ticker="AAPL", form_type="10-K", filing_date="2024-10-30")
        assert f.accession_number == ""
        assert f.local_path == ""
        assert f.primary_doc_url == ""

    def test_filing_serialization(self) -> None:
        f = Filing(
            ticker="AAPL",
            form_type="10-K",
            filing_date="2024-10-30",
            accession_number="0000320193-24-000123",
            primary_doc_url="https://www.sec.gov/Archives/edgar/data/0000320193/",
        )
        restored = Filing.model_validate(f.model_dump())
        assert restored == f
