"""Document chunker — splits ingested documents into embedding-ready chunks.

Supports multiple strategies: fixed-token sliding window, speaker-turn splitting
(for concalls), and single-chunk summaries (for fundamentals/shareholding).
Uses tiktoken for token counting.
"""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class Chunk(BaseModel, frozen=True):
    """A single embedding-ready text chunk."""

    chunk_id: str
    text: str
    token_count: int
    entity_id: str
    source_type: str
    source_metadata: dict[str, Any]
    section_heading: str | None = None
    jurisdiction: str = ""


# ---------------------------------------------------------------------------
# Tiktoken helpers (lazy-loaded)
# ---------------------------------------------------------------------------

_ENCODER = None


def _get_encoder() -> Any:
    global _ENCODER  # noqa: PLW0603
    if _ENCODER is None:
        import tiktoken

        _ENCODER = tiktoken.get_encoding("cl100k_base")
    return _ENCODER


def _count_tokens(text: str) -> int:
    return len(_get_encoder().encode(text))


def _make_chunk(
    text: str, entity_id: str, source_type: str, metadata: dict[str, Any],
    section_heading: str | None = None, jurisdiction: str = "",
) -> Chunk:
    return Chunk(
        chunk_id=str(uuid.uuid4()),
        text=text,
        token_count=_count_tokens(text),
        entity_id=entity_id,
        source_type=source_type,
        source_metadata=metadata,
        section_heading=section_heading,
        jurisdiction=jurisdiction,
    )


# ---------------------------------------------------------------------------
# Sliding window helper
# ---------------------------------------------------------------------------


def _sliding_window_chunks(
    text: str,
    window_tokens: int,
    overlap_tokens: int,
    entity_id: str,
    source_type: str,
    base_metadata: dict[str, Any],
    section_heading: str | None = None,
    jurisdiction: str = "",
) -> list[Chunk]:
    """Split text into overlapping chunks using a paragraph-aware sliding window."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    if not paragraphs:
        return []

    chunks: list[Chunk] = []
    current_parts: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _count_tokens(para)

        # Single paragraph exceeds window — force-split by sentences
        if para_tokens > window_tokens and not current_parts:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf: list[str] = []
            buf_tokens = 0
            for sent in sentences:
                st = _count_tokens(sent)
                if buf_tokens + st > window_tokens and buf:
                    chunks.append(_make_chunk(
                        " ".join(buf), entity_id, source_type, base_metadata,
                        section_heading, jurisdiction,
                    ))
                    # Keep overlap worth of sentences
                    overlap_buf: list[str] = []
                    overlap_t = 0
                    for s in reversed(buf):
                        t = _count_tokens(s)
                        if overlap_t + t > overlap_tokens:
                            break
                        overlap_buf.insert(0, s)
                        overlap_t += t
                    buf = overlap_buf
                    buf_tokens = overlap_t
                buf.append(sent)
                buf_tokens += st
            if buf:
                current_parts = buf
                current_tokens = buf_tokens
            continue

        if current_tokens + para_tokens > window_tokens and current_parts:
            chunks.append(_make_chunk(
                "\n\n".join(current_parts), entity_id, source_type, base_metadata,
                section_heading, jurisdiction,
            ))
            # Keep paragraphs from the end that fit within overlap
            overlap_parts: list[str] = []
            overlap_t = 0
            for p in reversed(current_parts):
                t = _count_tokens(p)
                if overlap_t + t > overlap_tokens:
                    break
                overlap_parts.insert(0, p)
                overlap_t += t
            current_parts = overlap_parts
            current_tokens = overlap_t

        current_parts.append(para)
        current_tokens += para_tokens

    if current_parts:
        chunks.append(_make_chunk(
            "\n\n".join(current_parts), entity_id, source_type, base_metadata,
            section_heading, jurisdiction,
        ))

    return chunks


# ---------------------------------------------------------------------------
# 1. PDF filing chunker
# ---------------------------------------------------------------------------

# Section heading patterns for 10-K and Indian annual reports
_10K_SECTIONS = re.compile(
    r"^(Item\s+\d+[A-Za-z]?\.\s*.+)$",
    re.MULTILINE | re.IGNORECASE,
)

_INDIAN_AR_SECTIONS = re.compile(
    r"^(Management Discussion and Analysis|Director['']?s[''']? Report|"
    r"Risk (?:Factors|Management)|Auditor['']?s[''']? Report|"
    r"Corporate Governance Report|Report on Corporate Governance|"
    r"Business Responsibility|Standalone Financial Statements|"
    r"Consolidated Financial Statements|Notes to Financial Statements|"
    r"Chairman['']?s[''']? (?:Letter|Message|Statement)|"
    r"CEO['']?s[''']? (?:Letter|Message|Statement))\s*$",
    re.MULTILINE | re.IGNORECASE,
)


def chunk_pdf_filing(
    pdf_path: Path,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Chunk an annual report or 10-K PDF into embedding-ready pieces.

    Uses section-boundary detection, then 800-token sliding window within
    each section. Falls back to full-document sliding window if no sections found.
    """
    from pypdf import PdfReader

    entity_id = metadata.get("entity_id", "")
    jurisdiction = metadata.get("jurisdiction", "")

    try:
        reader = PdfReader(str(pdf_path))
    except Exception:
        logger.warning("Failed to read PDF: %s", pdf_path)
        return []

    # Extract text page-by-page
    page_texts: list[tuple[int, str]] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        if text.strip():
            page_texts.append((i + 1, text))

    full_text = "\n\n".join(t for _, t in page_texts)

    if len(full_text.strip()) < 100:
        logger.warning("PDF text extraction yielded <100 chars: %s", pdf_path)
        return []

    # Detect section boundaries
    section_pattern = _INDIAN_AR_SECTIONS if jurisdiction.startswith("IN") else _10K_SECTIONS
    section_matches = list(section_pattern.finditer(full_text))

    if not section_matches:
        # No sections detected — sliding window over entire document
        return _sliding_window_chunks(
            full_text, window_tokens=800, overlap_tokens=100,
            entity_id=entity_id, source_type="pdf_filing",
            base_metadata={**metadata, "pdf_path": str(pdf_path)},
            jurisdiction=jurisdiction,
        )

    chunks: list[Chunk] = []
    for idx, match in enumerate(section_matches):
        heading = match.group(1).strip()
        start = match.start()
        end = section_matches[idx + 1].start() if idx + 1 < len(section_matches) else len(full_text)
        section_text = full_text[start:end].strip()

        if not section_text or _count_tokens(section_text) < 20:
            continue

        section_chunks = _sliding_window_chunks(
            section_text, window_tokens=800, overlap_tokens=100,
            entity_id=entity_id, source_type="pdf_filing",
            base_metadata={**metadata, "pdf_path": str(pdf_path)},
            section_heading=heading, jurisdiction=jurisdiction,
        )
        chunks.extend(section_chunks)

    # Also chunk any text before the first section
    preamble = full_text[:section_matches[0].start()].strip()
    if preamble and _count_tokens(preamble) >= 20:
        preamble_chunks = _sliding_window_chunks(
            preamble, window_tokens=800, overlap_tokens=100,
            entity_id=entity_id, source_type="pdf_filing",
            base_metadata={**metadata, "pdf_path": str(pdf_path)},
            section_heading="Preamble", jurisdiction=jurisdiction,
        )
        chunks.extend(preamble_chunks)

    return chunks


# ---------------------------------------------------------------------------
# 2. Concall (earnings call) chunker
# ---------------------------------------------------------------------------

_QA_BOUNDARY = re.compile(
    r"(?:^|\n)\s*(?:Q\s*&\s*A|Question\s+and\s+Answer|Q\s*&\s*A\s+Session)\s*\n",
    re.IGNORECASE,
)

_SPEAKER_TURN = re.compile(
    r"^([A-Z][a-zA-Z\s\.\-']+?)(?:\s*,\s*.+?|\s+--)\s*:?\s*\n",
    re.MULTILINE,
)


def chunk_concall(
    text: str,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Chunk an earnings call transcript by speaker turns and Q&A sections."""
    entity_id = metadata.get("entity_id", "")
    jurisdiction = metadata.get("jurisdiction", "")

    if not text or len(text.strip()) < 50:
        return []

    qa_match = _QA_BOUNDARY.search(text)

    if qa_match:
        prepared = text[:qa_match.start()]
        qa_section = text[qa_match.end():]
    else:
        prepared = text
        qa_section = ""

    chunks: list[Chunk] = []

    # Prepared remarks: split by speaker turns
    chunks.extend(
        _chunk_speaker_turns(
            prepared, entity_id, jurisdiction, metadata, "Prepared Remarks",
        )
    )

    # Q&A section
    if qa_section.strip():
        chunks.extend(
            _chunk_speaker_turns(
                qa_section, entity_id, jurisdiction, metadata, "Q&A",
            )
        )

    # Fallback: if speaker splitting yielded nothing, sliding-window the whole text
    if not chunks:
        chunks = _sliding_window_chunks(
            text, window_tokens=800, overlap_tokens=100,
            entity_id=entity_id, source_type="concall",
            base_metadata=metadata, jurisdiction=jurisdiction,
        )

    return chunks


def _chunk_speaker_turns(
    text: str,
    entity_id: str,
    jurisdiction: str,
    metadata: dict[str, Any],
    section_label: str,
) -> list[Chunk]:
    """Split text by speaker turns; each turn becomes 1 chunk (with sliding window if too long)."""
    turns = _SPEAKER_TURN.split(text)
    # _SPEAKER_TURN.split alternates: [pre-match, speaker1, speech1, speaker2, speech2, ...]

    chunks: list[Chunk] = []

    # Handle the first block (before any speaker match)
    if turns and turns[0].strip() and _count_tokens(turns[0].strip()) >= 20:
        heading = section_label
        chunks.extend(_sliding_window_chunks(
            turns[0].strip(), window_tokens=800, overlap_tokens=100,
            entity_id=entity_id, source_type="concall",
            base_metadata=metadata, section_heading=heading,
            jurisdiction=jurisdiction,
        ))

    # Process speaker-speech pairs
    i = 1
    while i + 1 < len(turns):
        speaker = turns[i].strip()
        speech = turns[i + 1].strip()
        i += 2

        if not speech or _count_tokens(speech) < 10:
            continue

        heading = f"{section_label} — {speaker}"
        token_count = _count_tokens(speech)

        if token_count <= 800:
            chunks.append(_make_chunk(
                speech, entity_id, "concall", metadata,
                section_heading=heading, jurisdiction=jurisdiction,
            ))
        else:
            chunks.extend(_sliding_window_chunks(
                speech, window_tokens=800, overlap_tokens=100,
                entity_id=entity_id, source_type="concall",
                base_metadata=metadata, section_heading=heading,
                jurisdiction=jurisdiction,
            ))

    return chunks


# ---------------------------------------------------------------------------
# 3. News chunker
# ---------------------------------------------------------------------------


def chunk_news(
    article_text: str,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Chunk a news article. Short articles → single chunk; long → sliding window."""
    entity_id = metadata.get("entity_id", "")
    jurisdiction = metadata.get("jurisdiction", "")

    if not article_text or len(article_text.strip()) < 20:
        return []

    token_count = _count_tokens(article_text)

    if token_count <= 600:
        return [_make_chunk(
            article_text.strip(), entity_id, "news", metadata,
            jurisdiction=jurisdiction,
        )]

    return _sliding_window_chunks(
        article_text.strip(), window_tokens=600, overlap_tokens=50,
        entity_id=entity_id, source_type="news",
        base_metadata=metadata, jurisdiction=jurisdiction,
    )


# ---------------------------------------------------------------------------
# 4. Fundamentals chunker
# ---------------------------------------------------------------------------


def chunk_fundamentals(
    fundamentals_obj: Any,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Convert a ScreenerFundamentals or YahooFundamentals into a prose chunk."""
    entity_id = metadata.get("entity_id", "")
    jurisdiction = metadata.get("jurisdiction", "")

    # Duck-type: ScreenerFundamentals has market_cap_cr, Yahoo has market_cap
    if hasattr(fundamentals_obj, "market_cap_cr"):
        prose = _screener_to_prose(fundamentals_obj)
    elif hasattr(fundamentals_obj, "market_cap"):
        prose = _yahoo_to_prose(fundamentals_obj)
    else:
        logger.warning("Unknown fundamentals type: %s", type(fundamentals_obj))
        return []

    return [_make_chunk(
        prose, entity_id, "fundamentals", metadata, jurisdiction=jurisdiction,
    )]


def _fmt_num(val: float | None, prefix: str = "", suffix: str = "") -> str:
    if val is None:
        return "N/A"
    if abs(val) >= 1000:
        return f"{prefix}{val:,.0f}{suffix}"
    return f"{prefix}{val:.2f}{suffix}"


def _screener_to_prose(f: Any) -> str:
    lines = [
        f"{f.name} ({f.ticker}).",
        f"Market cap: ₹{_fmt_num(f.market_cap_cr)} Cr.",
        f"Current price: ₹{_fmt_num(f.current_price)}.",
        f"P/E: {_fmt_num(f.pe_ratio)}. Book value: ₹{_fmt_num(f.book_value)}.",
        f"Dividend yield: {_fmt_num(f.dividend_yield)}%.",
        f"ROCE: {_fmt_num(f.roce)}%. ROE: {_fmt_num(f.roe)}%.",
        f"Debt/Equity: {_fmt_num(f.debt_to_equity)}. Interest coverage: {_fmt_num(f.interest_coverage)}.",
        f"Promoter holding: {_fmt_num(f.promoter_holding_pct)}%.",
        f"Promoter pledged: {_fmt_num(f.promoter_pledged_pct)}%.",
    ]

    # Growth rates
    cagrs = []
    if f.five_yr_revenue_cagr is not None:
        cagrs.append(f"Revenue CAGR (5yr): {f.five_yr_revenue_cagr:.1f}%")
    if f.five_yr_profit_cagr is not None:
        cagrs.append(f"Profit CAGR (5yr): {f.five_yr_profit_cagr:.1f}%")
    if f.five_yr_stock_cagr is not None:
        cagrs.append(f"Stock CAGR (5yr): {f.five_yr_stock_cagr:.1f}%")
    if cagrs:
        lines.append(" ".join(cagrs) + ".")

    # 5yr trends
    if f.sales_5yr:
        trend = ", ".join(f"{yv.year}: {_fmt_num(yv.value)}" for yv in f.sales_5yr)
        lines.append(f"5yr sales trend: {trend}.")
    if f.profit_5yr:
        trend = ", ".join(f"{yv.year}: {_fmt_num(yv.value)}" for yv in f.profit_5yr)
        lines.append(f"5yr profit trend: {trend}.")

    return " ".join(lines)


def _yahoo_to_prose(f: Any) -> str:
    lines = [
        f"{f.name} ({f.ticker}).",
        f"Market cap: ${_fmt_num(f.market_cap)}.",
        f"Current price: ${_fmt_num(f.current_price)}.",
        f"P/E (trailing): {_fmt_num(f.pe_ratio)}. P/E (forward): {_fmt_num(f.forward_pe)}.",
        f"PEG ratio: {_fmt_num(f.peg_ratio)}. Price/Book: {_fmt_num(f.price_to_book)}.",
        f"EPS (trailing): ${_fmt_num(f.eps_trailing)}. EPS (forward): ${_fmt_num(f.eps_forward)}.",
        f"Revenue: ${_fmt_num(f.revenue)}. Revenue growth: {_fmt_num(f.revenue_growth)}.",
        f"Profit margin: {_fmt_num(f.profit_margin)}. Operating margin: {_fmt_num(f.operating_margin)}.",
        f"ROE: {_fmt_num(f.roe)}. Debt/Equity: {_fmt_num(f.debt_to_equity)}.",
        f"Free cash flow: ${_fmt_num(f.free_cash_flow)}.",
        f"Beta: {_fmt_num(f.beta)}.",
        f"52-week range: ${_fmt_num(f.fifty_two_week_low)} — ${_fmt_num(f.fifty_two_week_high)}.",
    ]
    if f.sector:
        lines.append(f"Sector: {f.sector}. Industry: {f.industry}.")

    return " ".join(lines)


# ---------------------------------------------------------------------------
# 5. Shareholding chunker
# ---------------------------------------------------------------------------


def chunk_shareholding(
    shareholding_obj: Any,
    metadata: dict[str, Any],
) -> list[Chunk]:
    """Convert a ShareholdingPattern into a prose chunk describing quarterly trends."""
    entity_id = metadata.get("entity_id", "")
    jurisdiction = metadata.get("jurisdiction", "")

    quarters = getattr(shareholding_obj, "quarters", [])
    if not quarters:
        return []

    ticker = getattr(shareholding_obj, "ticker", "")
    parts = [f"Shareholding pattern for {ticker}."]

    for q in quarters:
        parts.append(
            f"{q.quarter}: Promoter {_fmt_num(q.promoter_pct)}%, "
            f"FII {_fmt_num(q.fii_pct)}%, "
            f"DII {_fmt_num(q.dii_pct)}%, "
            f"Public {_fmt_num(q.public_pct)}%."
        )

    # Trend analysis if we have ≥2 quarters
    if len(quarters) >= 2:
        first, last = quarters[-1], quarters[0]  # quarters are most-recent-first
        for label, attr in [
            ("Promoter", "promoter_pct"),
            ("FII", "fii_pct"),
            ("DII", "dii_pct"),
        ]:
            old = getattr(first, attr)
            new = getattr(last, attr)
            if old is not None and new is not None:
                diff = new - old
                if abs(diff) < 0.1:
                    direction = "stable"
                elif diff > 0:
                    direction = f"increased by {diff:.1f}pp"
                else:
                    direction = f"decreased by {abs(diff):.1f}pp"
                parts.append(f"{label} holding: {direction} over {len(quarters)} quarters.")

    prose = " ".join(parts)
    return [_make_chunk(
        prose, entity_id, "shareholding", metadata, jurisdiction=jurisdiction,
    )]
