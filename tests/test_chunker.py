"""Tests for ingestion/chunker.py — document chunking functions."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from ingestion.chunker import (
    Chunk,
    _count_tokens,
    _sliding_window_chunks,
    chunk_concall,
    chunk_fundamentals,
    chunk_news,
    chunk_pdf_filing,
    chunk_shareholding,
)

# ---------------------------------------------------------------------------
# Token counting
# ---------------------------------------------------------------------------


def test_count_tokens_sanity() -> None:
    count = _count_tokens("Hello world")
    assert count >= 2
    assert count <= 5


def test_count_tokens_empty() -> None:
    assert _count_tokens("") == 0


# ---------------------------------------------------------------------------
# Sliding window
# ---------------------------------------------------------------------------


def test_sliding_window_short_text() -> None:
    """Text shorter than window should produce 1 chunk."""
    chunks = _sliding_window_chunks(
        "Short paragraph here.",
        window_tokens=100,
        overlap_tokens=20,
        entity_id="TEST",
        source_type="test",
        base_metadata={},
    )
    assert len(chunks) == 1
    assert chunks[0].text == "Short paragraph here."


def test_sliding_window_long_text() -> None:
    """Long text with paragraph breaks should produce multiple overlapping chunks."""
    # Build text with multiple paragraphs totaling ~300 tokens
    paragraphs = [f"This is paragraph number {i} with some extra words to fill up tokens." for i in range(30)]
    text = "\n\n".join(paragraphs)
    chunks = _sliding_window_chunks(
        text,
        window_tokens=100,
        overlap_tokens=20,
        entity_id="TEST",
        source_type="test",
        base_metadata={},
    )
    assert len(chunks) >= 2


def test_sliding_window_preserves_metadata() -> None:
    chunks = _sliding_window_chunks(
        "Test content here.",
        window_tokens=100,
        overlap_tokens=10,
        entity_id="IN-NSE:RELIANCE",
        source_type="pdf_filing",
        base_metadata={"page": 1},
        section_heading="Risk Factors",
        jurisdiction="IN-NSE",
    )
    assert len(chunks) == 1
    assert chunks[0].entity_id == "IN-NSE:RELIANCE"
    assert chunks[0].source_type == "pdf_filing"
    assert chunks[0].section_heading == "Risk Factors"
    assert chunks[0].jurisdiction == "IN-NSE"


def test_sliding_window_empty_text() -> None:
    chunks = _sliding_window_chunks(
        "", window_tokens=100, overlap_tokens=10,
        entity_id="TEST", source_type="test", base_metadata={},
    )
    assert chunks == []


# ---------------------------------------------------------------------------
# PDF filing chunker
# ---------------------------------------------------------------------------


def _create_test_pdf(text_pages: list[str], path: Path) -> Path:
    """Create a minimal PDF with given page texts using pypdf."""
    from pypdf import PdfWriter
    from pypdf._page import PageObject
    from pypdf.generic import (
        ArrayObject,
        DictionaryObject,
        NameObject,
        TextStringObject,
    )

    writer = PdfWriter()
    for page_text in text_pages:
        # Create a minimal page with text content stream
        page = PageObject.create_blank_page(width=612, height=792)
        # We'll use a simpler approach: create a PDF and add text annotations
        writer.add_blank_page(width=612, height=792)

    writer.write(str(path))
    return path


def test_chunk_pdf_filing_basic(tmp_path: Path) -> None:
    """Test PDF chunking with a real PDF created by pypdf."""
    from pypdf import PdfWriter
    from io import BytesIO

    # Create a simple PDF with some text
    # Unfortunately pypdf's PdfWriter doesn't easily add text content,
    # so we test with the edge case of blank pages (should return [])
    pdf_path = tmp_path / "test.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with open(pdf_path, "wb") as f:
        writer.write(f)

    chunks = chunk_pdf_filing(
        pdf_path,
        {"entity_id": "IN-NSE:TEST", "jurisdiction": "IN-NSE"},
    )
    # Blank pages have no extractable text
    assert chunks == []


def test_chunk_pdf_filing_nonexistent(tmp_path: Path) -> None:
    """Non-existent PDF should return empty list gracefully."""
    chunks = chunk_pdf_filing(
        tmp_path / "nonexistent.pdf",
        {"entity_id": "TEST", "jurisdiction": "US"},
    )
    assert chunks == []


def test_chunk_pdf_filing_corrupt(tmp_path: Path) -> None:
    """Corrupt PDF should return empty list gracefully."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_text("this is not a PDF")
    chunks = chunk_pdf_filing(
        bad_pdf,
        {"entity_id": "TEST", "jurisdiction": "US"},
    )
    assert chunks == []


# ---------------------------------------------------------------------------
# Concall chunker
# ---------------------------------------------------------------------------

SAMPLE_CONCALL = """
Company Name -- Earnings Call Transcript

John Smith, CEO:
Good afternoon everyone. I'm pleased to report that our revenue grew by 15% year over year.
We saw strong performance across all segments. Our digital business continues to accelerate.

Jane Doe, CFO:
Thank you John. Let me walk you through the financials. Revenue came in at 50,000 crores.
Operating margin improved by 200 basis points to 28%.

Q & A Session

Analyst One, Goldman Sachs:
My question is about the capex guidance for next year. Can you share your plans?

John Smith, CEO:
Great question. We plan to invest 30,000 crores in capex next year, primarily focused on
expanding our green energy portfolio and 5G infrastructure.

Analyst Two, Morgan Stanley:
What about the margin outlook?

Jane Doe, CFO:
We expect margins to remain stable or improve slightly, driven by cost optimization initiatives.
"""


def test_chunk_concall_splits_qa() -> None:
    chunks = chunk_concall(SAMPLE_CONCALL, {"entity_id": "IN-NSE:RELIANCE", "jurisdiction": "IN-NSE"})
    assert len(chunks) >= 2

    # Check that some chunks have Q&A section headings
    headings = [c.section_heading for c in chunks if c.section_heading]
    assert any("Q&A" in h for h in headings) or any("Prepared" in h for h in headings)


def test_chunk_concall_empty() -> None:
    chunks = chunk_concall("", {"entity_id": "TEST"})
    assert chunks == []


def test_chunk_concall_short() -> None:
    chunks = chunk_concall("Too short", {"entity_id": "TEST"})
    assert chunks == []


def test_chunk_concall_no_qa_boundary() -> None:
    """Text without Q&A boundary should still be chunked by speaker turns."""
    text = """
John Smith, CEO:
We had a great quarter with strong revenue growth across all segments.
Our digital transformation continues to show results.

Jane Doe, CFO:
Revenue increased 20% year over year. EBITDA margins expanded to 30%.
"""
    chunks = chunk_concall(text, {"entity_id": "TEST", "jurisdiction": "IN-NSE"})
    assert len(chunks) >= 1


# ---------------------------------------------------------------------------
# News chunker
# ---------------------------------------------------------------------------


def test_chunk_news_short_article() -> None:
    text = "Reliance Industries reported strong Q3 results with revenue up 15%."
    chunks = chunk_news(text, {"entity_id": "IN-NSE:RELIANCE", "jurisdiction": "IN-NSE"})
    assert len(chunks) == 1
    assert chunks[0].source_type == "news"


def test_chunk_news_long_article() -> None:
    # Build text well over 600 tokens with paragraph breaks
    paragraphs = [
        f"Paragraph {i}. The company reported strong quarterly results. Revenue increased significantly "
        f"across all business segments including digital services and retail."
        for i in range(60)
    ]
    text = "\n\n".join(paragraphs)
    chunks = chunk_news(text, {"entity_id": "TEST", "jurisdiction": "IN-NSE"})
    assert len(chunks) >= 2


def test_chunk_news_empty() -> None:
    chunks = chunk_news("", {"entity_id": "TEST"})
    assert chunks == []


# ---------------------------------------------------------------------------
# Fundamentals chunker
# ---------------------------------------------------------------------------


def test_chunk_fundamentals_screener() -> None:
    """ScreenerFundamentals (duck-typed via market_cap_cr) should produce 1 prose chunk."""
    from ingestion.india.screener import ScreenerFundamentals, YearValue

    fund = ScreenerFundamentals(
        ticker="RELIANCE",
        name="Reliance Industries",
        market_cap_cr=1982000,
        current_price=1315,
        pe_ratio=25.4,
        book_value=1050,
        dividend_yield=0.5,
        roce=9.8,
        roe=8.5,
        debt_to_equity=0.4,
        interest_coverage=5.2,
        promoter_holding_pct=50.3,
        promoter_pledged_pct=0.0,
        five_yr_revenue_cagr=12.5,
        five_yr_profit_cagr=10.2,
        five_yr_stock_cagr=15.0,
        sales_5yr=[
            YearValue(year="2020", value=500000),
            YearValue(year="2021", value=550000),
        ],
    )

    chunks = chunk_fundamentals(fund, {"entity_id": "IN-NSE:RELIANCE", "jurisdiction": "IN-NSE"})
    assert len(chunks) == 1
    assert chunks[0].source_type == "fundamentals"
    assert "Reliance" in chunks[0].text
    assert "ROCE" in chunks[0].text
    assert "9.8" in chunks[0].text


def test_chunk_fundamentals_yahoo() -> None:
    """YahooFundamentals (duck-typed via market_cap) should produce 1 prose chunk."""
    from ingestion.us.yahoo_finance import YahooFundamentals

    fund = YahooFundamentals(
        ticker="AAPL",
        name="Apple Inc.",
        market_cap=3000000000000,
        current_price=190.5,
        pe_ratio=30.2,
        forward_pe=28.0,
        peg_ratio=2.5,
        roe=0.15,
        sector="Technology",
        industry="Consumer Electronics",
    )

    chunks = chunk_fundamentals(fund, {"entity_id": "US:AAPL", "jurisdiction": "US"})
    assert len(chunks) == 1
    assert chunks[0].source_type == "fundamentals"
    assert "Apple" in chunks[0].text


# ---------------------------------------------------------------------------
# Shareholding chunker
# ---------------------------------------------------------------------------


def test_chunk_shareholding_basic() -> None:
    from ingestion.india.screener import QuarterHolding, ShareholdingPattern

    pattern = ShareholdingPattern(
        ticker="RELIANCE",
        quarters=[
            QuarterHolding(quarter="Dec 2024", promoter_pct=50.3, fii_pct=23.5, dii_pct=14.1, public_pct=12.1),
            QuarterHolding(quarter="Sep 2024", promoter_pct=50.3, fii_pct=23.2, dii_pct=14.3, public_pct=12.2),
            QuarterHolding(quarter="Jun 2024", promoter_pct=50.3, fii_pct=22.8, dii_pct=14.5, public_pct=12.4),
            QuarterHolding(quarter="Mar 2024", promoter_pct=50.3, fii_pct=22.5, dii_pct=14.8, public_pct=12.4),
        ],
    )

    chunks = chunk_shareholding(pattern, {"entity_id": "IN-NSE:RELIANCE", "jurisdiction": "IN-NSE"})
    assert len(chunks) == 1
    assert chunks[0].source_type == "shareholding"
    assert "Promoter" in chunks[0].text
    assert "RELIANCE" in chunks[0].text
    # Should include trend analysis
    assert "stable" in chunks[0].text or "increased" in chunks[0].text or "decreased" in chunks[0].text


def test_chunk_shareholding_empty_quarters() -> None:
    from ingestion.india.screener import ShareholdingPattern

    pattern = ShareholdingPattern(ticker="TCS", quarters=[])
    chunks = chunk_shareholding(pattern, {"entity_id": "IN-NSE:TCS"})
    assert chunks == []


# ---------------------------------------------------------------------------
# Chunk model
# ---------------------------------------------------------------------------


def test_chunk_is_frozen() -> None:
    chunk = Chunk(
        chunk_id="test-id",
        text="hello",
        token_count=1,
        entity_id="TEST",
        source_type="test",
        source_metadata={},
    )
    with pytest.raises(Exception):  # frozen model
        chunk.text = "modified"  # type: ignore[misc]
