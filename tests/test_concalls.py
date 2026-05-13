"""Tests for ingestion/india/concalls.py — earnings call transcript fetcher."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import CachedHTTPClient
from ingestion.india.concalls import (
    ConcallTranscript,
    _extract_date_from_text,
    _extract_quarter_from_text,
    _infer_quarter,
    _name_to_search_slug,
    _ticker_from_entity_id,
    fetch_concalls,
)

# ---------------------------------------------------------------------------
# Sample HTML fixtures
# ---------------------------------------------------------------------------

SAMPLE_RESEARCHBYTES_PAGE = """
<html>
<body>
<h1>Reliance Industries</h1>
<div class="documents">
  <a href="/documents/reliance-q3-fy25-concall.pdf">Q3 FY25 Concall Transcript</a>
  <a href="/documents/reliance-q2-fy25-concall.pdf">Q2 FY25 Conference Call Transcript</a>
  <a href="https://example.com/reliance-q1-fy25-concall.pdf">Q1 FY25 Earnings Call</a>
  <a href="/documents/reliance-ar-2024.pdf">Annual Report FY24</a>
</div>
</body>
</html>
"""

SAMPLE_RESEARCHBYTES_SEARCH = """
<html>
<body>
<div class="search-results">
  <a href="/company/reliance-industries/">Reliance Industries</a>
</div>
</body>
</html>
"""

EMPTY_HTML = "<html><body><h1>Not Found</h1></body></html>"


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestTickerFromEntityId:
    def test_full_entity_id(self) -> None:
        assert _ticker_from_entity_id("IN-NSE:RELIANCE") == "RELIANCE"

    def test_bare_ticker(self) -> None:
        assert _ticker_from_entity_id("RELIANCE") == "RELIANCE"


class TestNameToSearchSlug:
    def test_simple_name(self) -> None:
        assert _name_to_search_slug("RELIANCE") == "reliance"

    def test_with_suffix(self) -> None:
        assert _name_to_search_slug("Reliance Industries Limited") == "reliance-industries"

    def test_with_ltd(self) -> None:
        assert _name_to_search_slug("TCS Ltd") == "tcs"


class TestExtractQuarterFromText:
    def test_q3_fy25(self) -> None:
        assert _extract_quarter_from_text("Q3 FY25 Concall Transcript") == "Q3 FY25"

    def test_q1_fy2024(self) -> None:
        assert _extract_quarter_from_text("q1 fy 2024 earnings call") == "Q1 FY2024"

    def test_no_quarter(self) -> None:
        assert _extract_quarter_from_text("Annual Report 2024") == "Unknown"


class TestExtractDateFromText:
    def test_iso_date(self) -> None:
        assert _extract_date_from_text("Filed on 2024-10-15 for Q2") == "2024-10-15"

    def test_month_year(self) -> None:
        assert _extract_date_from_text("January 2025 call") == "2025-01-01"

    def test_no_date(self) -> None:
        assert _extract_date_from_text("Q3 FY25 Concall") == ""


class TestInferQuarter:
    def test_q1(self) -> None:
        assert _infer_quarter("2024-05-15") == "Q1 FY25"

    def test_q2(self) -> None:
        assert _infer_quarter("2024-08-15") == "Q2 FY25"

    def test_q3(self) -> None:
        assert _infer_quarter("2024-11-15") == "Q3 FY25"

    def test_q4(self) -> None:
        assert _infer_quarter("2025-02-15") == "Q4 FY25"

    def test_invalid_date(self) -> None:
        assert _infer_quarter("not-a-date") == "not-a-date"


# ---------------------------------------------------------------------------
# Integration tests: fetch_concalls
# ---------------------------------------------------------------------------


class TestFetchConcalls:
    @respx.mock
    async def test_researchbytes_success(self, tmp_path: Path) -> None:
        """Should parse concall links from ResearchBytes page."""
        respx.get("https://www.researchbytes.com/company/reliance/").mock(
            return_value=httpx.Response(200, text=SAMPLE_RESEARCHBYTES_PAGE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            transcripts = await fetch_concalls("IN-NSE:RELIANCE", num_quarters=4)
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        # Should find 3 concall links (AR is excluded since no concall keyword)
        assert len(transcripts) == 3
        assert all(isinstance(t, ConcallTranscript) for t in transcripts)
        assert all(t.available for t in transcripts)
        assert transcripts[0].quarter == "Q3 FY25"

    @respx.mock
    async def test_researchbytes_search_fallback(self, tmp_path: Path) -> None:
        """Should try search when direct company page fails."""
        # Direct page returns 404
        respx.get("https://www.researchbytes.com/company/reliance/").mock(
            return_value=httpx.Response(404, text="")
        )
        # Search page finds results with concall links
        respx.get("https://www.researchbytes.com/search/").mock(
            return_value=httpx.Response(200, text=SAMPLE_RESEARCHBYTES_PAGE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            transcripts = await fetch_concalls("IN-NSE:RELIANCE")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(transcripts) >= 1

    @respx.mock
    async def test_all_sources_fail_returns_unavailable(self, tmp_path: Path) -> None:
        """When all sources fail, should return single unavailable transcript."""
        # ResearchBytes 404
        respx.get("https://www.researchbytes.com/company/fakeco/").mock(
            return_value=httpx.Response(404, text="")
        )
        respx.get("https://www.researchbytes.com/search/").mock(
            return_value=httpx.Response(404, text="")
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            transcripts = await fetch_concalls("IN-NSE:FAKECO", bse_code="")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        # Should return single entry with available=False
        assert len(transcripts) == 1
        assert not transcripts[0].available
        assert transcripts[0].quarter == "N/A"

    @respx.mock
    async def test_unavailable_is_not_a_crash(self, tmp_path: Path) -> None:
        """Concall unavailability is a handled state, not an exception."""
        respx.get("https://www.researchbytes.com/company/fakeco/").mock(
            return_value=httpx.Response(200, text=EMPTY_HTML)
        )
        respx.get("https://www.researchbytes.com/search/").mock(
            return_value=httpx.Response(200, text=EMPTY_HTML)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            # Should NOT raise — this is a known-and-handled state
            transcripts = await fetch_concalls("IN-NSE:FAKECO", bse_code="")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(transcripts) == 1
        assert not transcripts[0].available

    @respx.mock
    async def test_connection_error_degrades_gracefully(self, tmp_path: Path) -> None:
        """Connection errors should degrade to unavailable, not crash."""
        respx.get("https://www.researchbytes.com/company/reliance/").mock(
            side_effect=httpx.ConnectError("timeout")
        )
        respx.get("https://www.researchbytes.com/search/").mock(
            side_effect=httpx.ConnectError("timeout")
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            transcripts = await fetch_concalls("IN-NSE:RELIANCE", bse_code="")
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(transcripts) == 1
        assert not transcripts[0].available

    @respx.mock
    async def test_limit_num_quarters(self, tmp_path: Path) -> None:
        """Should respect num_quarters limit."""
        respx.get("https://www.researchbytes.com/company/reliance/").mock(
            return_value=httpx.Response(200, text=SAMPLE_RESEARCHBYTES_PAGE)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["www.researchbytes.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            transcripts = await fetch_concalls("IN-NSE:RELIANCE", num_quarters=2)
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(transcripts) <= 2


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_concall_transcript_frozen(self) -> None:
        t = ConcallTranscript(quarter="Q3 FY25")
        with pytest.raises(Exception):
            t.quarter = "Q2 FY25"  # type: ignore[misc]

    def test_concall_transcript_defaults(self) -> None:
        t = ConcallTranscript(quarter="Q3 FY25")
        assert t.date == ""
        assert t.source_url == ""
        assert t.local_pdf_path == ""
        assert t.extracted_text is None
        assert t.available is True

    def test_unavailable_transcript(self) -> None:
        t = ConcallTranscript(quarter="N/A", available=False)
        assert not t.available
        assert t.quarter == "N/A"

    def test_serialization_roundtrip(self) -> None:
        t = ConcallTranscript(
            quarter="Q3 FY25",
            date="2025-01-15",
            source_url="https://example.com/concall.pdf",
            available=True,
        )
        restored = ConcallTranscript.model_validate(t.model_dump())
        assert restored == t
