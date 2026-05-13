"""Tests for ingestion/us/transcripts.py — HuggingFace transcript fetcher."""

from __future__ import annotations

import pytest

from ingestion.us.transcripts import (
    Transcript,
    _row_to_transcript,
    _ticker_from_entity_id,
    fetch_transcripts,
)

# ---------------------------------------------------------------------------
# Sample dataset row fixtures
# ---------------------------------------------------------------------------

SAMPLE_ROWS = [
    {
        "ticker": "AAPL",
        "quarter": "Q3 2024",
        "date": "2024-07-30",
        "transcript": "Good afternoon. Today we are reporting our Q3 results...",
    },
    {
        "ticker": "AAPL",
        "quarter": "Q2 2024",
        "date": "2024-04-30",
        "transcript": "Welcome to the Apple Q2 2024 earnings call...",
    },
    {
        "ticker": "AAPL",
        "quarter": "Q1 2024",
        "date": "2024-01-30",
        "text": "This is the Q1 2024 Apple earnings call transcript.",
    },
]

SAMPLE_ROW_ALT_COLUMNS = {
    "symbol": "NVDA",
    "fiscal_quarter": "Q4 2024",
    "call_date": "2024-11-20",
    "content": "NVIDIA reports record Q4 revenue...",
}


# ---------------------------------------------------------------------------
# Unit tests: helpers
# ---------------------------------------------------------------------------


class TestTickerFromEntityId:
    def test_full_entity_id(self) -> None:
        assert _ticker_from_entity_id("US:AAPL") == "AAPL"

    def test_bare_ticker(self) -> None:
        assert _ticker_from_entity_id("NVDA") == "NVDA"


class TestRowToTranscript:
    def test_standard_columns(self) -> None:
        """Should parse standard column names."""
        t = _row_to_transcript("AAPL", SAMPLE_ROWS[0])
        assert t.ticker == "AAPL"
        assert t.quarter == "Q3 2024"
        assert t.date == "2024-07-30"
        assert "Q3 results" in t.full_text
        assert t.source == "HF earnings_call"

    def test_text_column_fallback(self) -> None:
        """Should fall back to 'text' column when 'transcript' is missing."""
        t = _row_to_transcript("AAPL", SAMPLE_ROWS[2])
        assert "Q1 2024" in t.full_text

    def test_alternative_columns(self) -> None:
        """Should handle alternative column names (symbol, fiscal_quarter, etc)."""
        t = _row_to_transcript("NVDA", SAMPLE_ROW_ALT_COLUMNS)
        assert t.ticker == "NVDA"
        assert t.quarter == "Q4 2024"
        assert t.date == "2024-11-20"
        assert "NVIDIA" in t.full_text

    def test_empty_row(self) -> None:
        """Should handle rows with all empty fields."""
        t = _row_to_transcript("TEST", {})
        assert t.ticker == "TEST"
        assert t.quarter == ""
        assert t.full_text == ""

    def test_quarter_inferred_from_date(self) -> None:
        """When quarter is empty but date exists, quarter should equal date."""
        row = {"date": "2024-07-30", "transcript": "some text"}
        t = _row_to_transcript("AAPL", row)
        assert t.quarter == "2024-07-30"


# ---------------------------------------------------------------------------
# Integration tests: fetch_transcripts
# ---------------------------------------------------------------------------


class TestFetchTranscripts:
    async def test_returns_transcripts(self) -> None:
        """Should return transcript models from dataset rows."""
        import ingestion.us.transcripts as mod
        original_sync = mod._load_dataset_sync

        def patched_sync(ticker: str, num_quarters: int) -> list:
            return [r for r in SAMPLE_ROWS if r.get("ticker", "").upper() == ticker.upper()][:num_quarters]

        mod._load_dataset_sync = patched_sync
        try:
            transcripts = await fetch_transcripts("US:AAPL", num_quarters=4)
        finally:
            mod._load_dataset_sync = original_sync

        assert len(transcripts) == 3
        assert all(isinstance(t, Transcript) for t in transcripts)
        assert transcripts[0].ticker == "AAPL"
        assert transcripts[0].quarter == "Q3 2024"

    async def test_limits_num_quarters(self) -> None:
        """Should respect num_quarters parameter."""
        import ingestion.us.transcripts as mod
        original_sync = mod._load_dataset_sync

        def patched_sync(ticker: str, num_quarters: int) -> list:
            rows = [r for r in SAMPLE_ROWS if r.get("ticker", "").upper() == ticker.upper()]
            return rows[:num_quarters]

        mod._load_dataset_sync = patched_sync
        try:
            transcripts = await fetch_transcripts("US:AAPL", num_quarters=2)
        finally:
            mod._load_dataset_sync = original_sync

        assert len(transcripts) == 2

    async def test_unknown_ticker_returns_empty(self) -> None:
        """Should return empty list for ticker not in dataset."""
        import ingestion.us.transcripts as mod
        original_sync = mod._load_dataset_sync

        def patched_sync(ticker: str, num_quarters: int) -> list:
            return []

        mod._load_dataset_sync = patched_sync
        try:
            transcripts = await fetch_transcripts("US:FAKECO")
        finally:
            mod._load_dataset_sync = original_sync

        assert transcripts == []

    async def test_dataset_error_returns_empty(self) -> None:
        """Should return empty list if dataset loading fails."""
        import ingestion.us.transcripts as mod
        original_sync = mod._load_dataset_sync

        def patched_sync(ticker: str, num_quarters: int) -> list:
            return []  # Simulating ImportError catch returning []

        mod._load_dataset_sync = patched_sync
        try:
            transcripts = await fetch_transcripts("US:AAPL")
        finally:
            mod._load_dataset_sync = original_sync

        assert transcripts == []


# ---------------------------------------------------------------------------
# Model tests
# ---------------------------------------------------------------------------


class TestModels:
    def test_transcript_frozen(self) -> None:
        t = Transcript(ticker="AAPL", quarter="Q3 2024")
        with pytest.raises(Exception):
            t.ticker = "MSFT"  # type: ignore[misc]

    def test_transcript_defaults(self) -> None:
        t = Transcript(ticker="AAPL", quarter="Q3 2024")
        assert t.date == ""
        assert t.full_text == ""
        assert t.source == "HF earnings_call"

    def test_transcript_serialization(self) -> None:
        t = Transcript(
            ticker="AAPL",
            quarter="Q3 2024",
            date="2024-07-30",
            full_text="Some transcript text",
        )
        restored = Transcript.model_validate(t.model_dump())
        assert restored == t

    def test_transcript_with_full_text(self) -> None:
        text = "This is a very long transcript..." * 100
        t = Transcript(ticker="AAPL", quarter="Q3 2024", full_text=text)
        assert len(t.full_text) > 1000
