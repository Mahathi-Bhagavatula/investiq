"""Tests for ingestion/india/nse_bse.py — BSE/NSE data fetcher."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
import pytest
import respx

if TYPE_CHECKING:
    from pathlib import Path

from ingestion.cache import CachedHTTPClient
from ingestion.india.nse_bse import (
    Announcement,
    QuarterlyResult,
    _infer_quarter,
    _parse_bse_date,
    _parse_number,
    fetch_annual_report_pdf,
    fetch_quarterly_results,
    fetch_recent_announcements,
)

# ---------------------------------------------------------------------------
# Sample BSE API response fixtures
# ---------------------------------------------------------------------------

SAMPLE_BSE_ANNOUNCEMENTS = json.dumps({
    "Table": [
        {
            "NEWSSUB": "Board Meeting Outcome - Financial Results",
            "NEWS_DT": "15/01/2025 16:30:00",
            "CATEGORYNAME": "Board Meeting",
            "ATTACHMENTNAME": "Reliance_Q3FY25_Results.pdf",
            "SCRIP_CD": "500325",
        },
        {
            "NEWSSUB": "Announcement under Regulation 30",
            "NEWS_DT": "10/01/2025 10:00:00",
            "CATEGORYNAME": "General",
            "ATTACHMENTNAME": "",
            "SCRIP_CD": "500325",
        },
        {
            "NEWSSUB": "Annual Report for FY 2023-24",
            "NEWS_DT": "20/08/2024 12:00:00",
            "CATEGORYNAME": "Annual Report",
            "ATTACHMENTNAME": "Reliance_AR_2024.pdf",
            "SCRIP_CD": "500325",
        },
        {
            "NEWSSUB": "Financial Results for Q2 FY25",
            "NEWS_DT": "14/10/2024 18:00:00",
            "CATEGORYNAME": "Financial Result",
            "ATTACHMENTNAME": "Reliance_Q2FY25.pdf",
            "SCRIP_CD": "500325",
        },
        {
            "NEWSSUB": "Financial Results for Q1 FY25",
            "NEWS_DT": "19/07/2024 17:00:00",
            "CATEGORYNAME": "Financial Result",
            "ATTACHMENTNAME": "Reliance_Q1FY25.pdf",
            "SCRIP_CD": "500325",
        },
    ]
})

SAMPLE_PDF_CONTENT = b"%PDF-1.4 fake pdf content for testing"


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestParseBseDate:
    def test_dd_mm_yyyy_with_time(self) -> None:
        assert _parse_bse_date("15/01/2025 16:30:00") == "2025-01-15"

    def test_dd_mm_yyyy(self) -> None:
        assert _parse_bse_date("20/08/2024") == "2024-08-20"

    def test_iso_format(self) -> None:
        assert _parse_bse_date("2024-08-20T12:00:00") == "2024-08-20"

    def test_fallback(self) -> None:
        result = _parse_bse_date("unknown format")
        assert result == "unknown format"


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


class TestParseNumber:
    def test_valid(self) -> None:
        assert _parse_number("12,345.67") == 12345.67

    def test_na(self) -> None:
        assert _parse_number("NA") is None

    def test_none(self) -> None:
        assert _parse_number(None) is None

    def test_dash(self) -> None:
        assert _parse_number("--") is None


# ---------------------------------------------------------------------------
# Integration tests: fetch_recent_announcements
# ---------------------------------------------------------------------------


class TestFetchRecentAnnouncements:
    @respx.mock
    async def test_bse_announcements(self, tmp_path: Path) -> None:
        """Should parse BSE API JSON response into Announcement models."""
        respx.get("https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w").mock(
            return_value=httpx.Response(200, text=SAMPLE_BSE_ANNOUNCEMENTS)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["api.bseindia.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            announcements = await fetch_recent_announcements(
                "IN-NSE:RELIANCE", days=365, bse_code="500325"
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(announcements) >= 3
        assert all(isinstance(a, Announcement) for a in announcements)
        assert announcements[0].source == "BSE"

        # Should be sorted by date descending
        dates = [a.date for a in announcements]
        assert dates == sorted(dates, reverse=True)

    @respx.mock
    async def test_bse_pdf_urls_are_absolute(self, tmp_path: Path) -> None:
        """PDF URLs from BSE should be made absolute."""
        respx.get("https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w").mock(
            return_value=httpx.Response(200, text=SAMPLE_BSE_ANNOUNCEMENTS)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["api.bseindia.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            announcements = await fetch_recent_announcements(
                "IN-NSE:RELIANCE", days=365, bse_code="500325"
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        for a in announcements:
            if a.pdf_url:
                assert a.pdf_url.startswith("https://")

    @respx.mock
    async def test_no_bse_code_falls_to_nse(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without BSE code, should attempt NSE fallback."""
        # Mock the nsepy fallback to return empty
        import ingestion.india.nse_bse as mod

        async def fake_nse(client: object, ticker: str, from_d: object, to_d: object) -> list:
            return []

        monkeypatch.setattr(mod, "_fetch_nse_announcements", fake_nse)

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            announcements = await fetch_recent_announcements(
                "IN-NSE:RELIANCE", days=30, bse_code=""
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert announcements == []

    @respx.mock
    async def test_bse_api_failure(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """BSE API failure should fall back gracefully."""
        respx.get("https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w").mock(
            side_effect=httpx.ConnectError("timeout")
        )

        import ingestion.india.nse_bse as mod

        async def fake_nse(client: object, ticker: str, from_d: object, to_d: object) -> list:
            return [{"date": "2025-01-01", "category": "Test", "headline": "NSE fallback"}]

        monkeypatch.setattr(mod, "_fetch_nse_announcements", fake_nse)

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["api.bseindia.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            announcements = await fetch_recent_announcements(
                "IN-NSE:RELIANCE", days=90, bse_code="500325"
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        # Should get NSE fallback results
        assert len(announcements) == 1
        assert announcements[0].source == "NSE"


# ---------------------------------------------------------------------------
# Integration tests: fetch_quarterly_results
# ---------------------------------------------------------------------------


class TestFetchQuarterlyResults:
    @respx.mock
    async def test_parses_quarterly_results(self, tmp_path: Path) -> None:
        """Should extract quarterly result filings from BSE announcements."""
        respx.get("https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w").mock(
            return_value=httpx.Response(200, text=SAMPLE_BSE_ANNOUNCEMENTS)
        )

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path, rate_limit_delay=0)
            self._robots_cache["api.bseindia.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            results = await fetch_quarterly_results(
                "IN-NSE:RELIANCE", num_quarters=4, bse_code="500325"
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]

        assert len(results) >= 1
        assert all(isinstance(r, QuarterlyResult) for r in results)
        # At least one should have a filing date
        has_date = any(r.filing_date for r in results)
        assert has_date

    @respx.mock
    async def test_no_bse_code(self, tmp_path: Path) -> None:
        """Without BSE code should return empty list."""
        results = await fetch_quarterly_results("IN-NSE:RELIANCE", bse_code="")
        assert results == []


# ---------------------------------------------------------------------------
# Integration tests: fetch_annual_report_pdf
# ---------------------------------------------------------------------------


class TestFetchAnnualReportPdf:
    @respx.mock
    async def test_downloads_annual_report(self, tmp_path: Path) -> None:
        """Should find and download the annual report PDF."""
        respx.get("https://api.bseindia.com/BseIndiaAPI/api/AnnGetData/w").mock(
            return_value=httpx.Response(200, text=SAMPLE_BSE_ANNOUNCEMENTS)
        )
        respx.get(
            "https://www.bseindia.com/xml-data/corpfiling/AttachLive/Reliance_AR_2024.pdf"
        ).mock(
            return_value=httpx.Response(200, text="fake pdf binary content")
        )

        import ingestion.india.nse_bse as mod

        original_downloads = mod.DOWNLOADS_DIR
        mod.DOWNLOADS_DIR = tmp_path / "downloads"

        original_init = CachedHTTPClient.__init__

        def patched_init(self: CachedHTTPClient, **kwargs: object) -> None:
            original_init(self, cache_dir=tmp_path / "cache", rate_limit_delay=0)
            self._robots_cache["api.bseindia.com"] = None
            self._robots_cache["www.bseindia.com"] = None

        CachedHTTPClient.__init__ = patched_init  # type: ignore[assignment]
        try:
            path = await fetch_annual_report_pdf(
                "IN-NSE:RELIANCE", bse_code="500325"
            )
        finally:
            CachedHTTPClient.__init__ = original_init  # type: ignore[assignment]
            mod.DOWNLOADS_DIR = original_downloads

        assert path is not None
        assert path.exists()
        assert "RELIANCE" in path.name
        assert "annual_report" in path.name

    async def test_no_bse_code_returns_none(self) -> None:
        """Without BSE code should return None."""
        path = await fetch_annual_report_pdf("IN-NSE:RELIANCE", bse_code="")
        assert path is None


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_announcement_frozen(self) -> None:
        ann = Announcement(
            date="2025-01-15",
            category="Board Meeting",
            headline="Test",
            source="BSE",
        )
        with pytest.raises(Exception):
            ann.headline = "Modified"  # type: ignore[misc]

    def test_quarterly_result_defaults(self) -> None:
        qr = QuarterlyResult(quarter="Q3 FY25")
        assert qr.revenue is None
        assert qr.profit is None
        assert qr.eps is None
        assert qr.filing_date == ""
        assert qr.source_pdf_url == ""

    def test_announcement_serialization(self) -> None:
        ann = Announcement(
            date="2025-01-15",
            category="General",
            headline="Test announcement",
            pdf_url="https://example.com/test.pdf",
            source="BSE",
        )
        restored = Announcement.model_validate(ann.model_dump())
        assert restored == ann
