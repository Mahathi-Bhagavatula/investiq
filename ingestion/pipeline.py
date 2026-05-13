"""Ingestion orchestrator — coordinates fetch, chunk, embed, and store.

Given an entity ID or query, runs the appropriate data source fetchers,
chunks the results, generates embeddings, and upserts into Milvus + SQLite.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)


class IngestionReport(BaseModel, frozen=True):
    """Summary of a completed ingestion run."""

    entity_id: str
    started_at: str
    finished_at: str
    chunks_per_source: dict[str, int]
    total_chunks: int
    errors: list[str]


# ---------------------------------------------------------------------------
# Source fetch helpers
# ---------------------------------------------------------------------------

_SEM_LIMIT = 5


async def _guarded(
    sem: asyncio.Semaphore,
    coro: Any,
    label: str,
    errors: list[str],
) -> Any:
    """Run a coroutine under a semaphore, catching exceptions gracefully."""
    async with sem:
        try:
            return await coro
        except Exception as exc:
            msg = f"{label}: {type(exc).__name__}: {exc}"
            logger.warning("Ingestion source failed — %s", msg)
            errors.append(msg)
            return None


# ---------------------------------------------------------------------------
# Indian sources
# ---------------------------------------------------------------------------


async def _fetch_indian_sources(
    entity_id: str,
    bse_code: str,
    sem: asyncio.Semaphore,
    errors: list[str],
) -> list[Any]:
    """Fetch all Indian data sources in parallel, returning raw results."""
    from ingestion.india.concalls import fetch_concalls
    from ingestion.india.moneycontrol import fetch_recent_news
    from ingestion.india.nse_bse import fetch_annual_report_pdf
    from ingestion.india.screener import fetch_fundamentals, fetch_shareholding_pattern

    tasks = [
        _guarded(sem, fetch_fundamentals(entity_id), "screener_fundamentals", errors),
        _guarded(sem, fetch_shareholding_pattern(entity_id), "screener_shareholding", errors),
        _guarded(sem, fetch_recent_news(entity_id), "moneycontrol_news", errors),
        _guarded(
            sem,
            fetch_concalls(entity_id, num_quarters=4, bse_code=bse_code),
            "concalls",
            errors,
        ),
        _guarded(
            sem,
            fetch_annual_report_pdf(entity_id, bse_code=bse_code),
            "annual_report",
            errors,
        ),
    ]

    return await asyncio.gather(*tasks)


def _chunk_indian_results(
    results: list[Any],
    entity_id: str,
    jurisdiction: str,
    errors: list[str],
) -> list[Any]:
    """Chunk raw Indian fetch results into Chunk objects."""
    from ingestion.chunker import (
        chunk_concall,
        chunk_fundamentals,
        chunk_news,
        chunk_pdf_filing,
        chunk_shareholding,
    )

    fundamentals, shareholding, news_items, concalls, ar_path = results
    meta = {"entity_id": entity_id, "jurisdiction": jurisdiction}
    all_chunks: list[Any] = []

    # Fundamentals
    if fundamentals is not None:
        try:
            all_chunks.extend(chunk_fundamentals(fundamentals, meta))
        except Exception as exc:
            errors.append(f"chunk_fundamentals: {exc}")

    # Shareholding
    if shareholding is not None:
        try:
            all_chunks.extend(chunk_shareholding(shareholding, meta))
        except Exception as exc:
            errors.append(f"chunk_shareholding: {exc}")

    # News
    if news_items:
        for item in news_items:
            try:
                text = getattr(item, "summary", "") or getattr(item, "title", "")
                if text:
                    news_meta = {
                        **meta,
                        "title": getattr(item, "title", ""),
                        "url": getattr(item, "url", ""),
                        "date": getattr(item, "date", ""),
                    }
                    all_chunks.extend(chunk_news(text, news_meta))
            except Exception as exc:
                errors.append(f"chunk_news: {exc}")

    # Concalls
    if concalls:
        for transcript in concalls:
            if not getattr(transcript, "available", True):
                continue
            text = getattr(transcript, "extracted_text", None) or ""
            if not text and getattr(transcript, "local_pdf_path", ""):
                # Try PDF extraction
                try:
                    from pypdf import PdfReader

                    reader = PdfReader(transcript.local_pdf_path)
                    text = "\n".join(
                        (p.extract_text() or "") for p in reader.pages
                    )
                except Exception as exc:
                    errors.append(f"concall_pdf_extract: {exc}")
            if text:
                concall_meta = {
                    **meta,
                    "quarter": getattr(transcript, "quarter", ""),
                    "source_url": getattr(transcript, "source_url", ""),
                }
                try:
                    all_chunks.extend(chunk_concall(text, concall_meta))
                except Exception as exc:
                    errors.append(f"chunk_concall: {exc}")

    # Annual report PDF
    if ar_path is not None:
        try:
            ar_meta = {**meta, "source": "annual_report"}
            all_chunks.extend(chunk_pdf_filing(Path(str(ar_path)), ar_meta))
        except Exception as exc:
            errors.append(f"chunk_annual_report: {exc}")

    return all_chunks


# ---------------------------------------------------------------------------
# US sources
# ---------------------------------------------------------------------------


async def _fetch_us_sources(
    entity_id: str,
    sem: asyncio.Semaphore,
    errors: list[str],
) -> list[Any]:
    """Fetch all US data sources in parallel."""
    from ingestion.us.sec_edgar import fetch_filings
    from ingestion.us.transcripts import fetch_transcripts
    from ingestion.us.yahoo_finance import fetch_fundamentals

    tasks = [
        _guarded(sem, fetch_fundamentals(entity_id), "yahoo_fundamentals", errors),
        _guarded(
            sem,
            fetch_filings(entity_id, download=True),
            "sec_filings",
            errors,
        ),
        _guarded(sem, fetch_transcripts(entity_id), "us_transcripts", errors),
    ]

    return await asyncio.gather(*tasks)


def _chunk_us_results(
    results: list[Any],
    entity_id: str,
    jurisdiction: str,
    errors: list[str],
) -> list[Any]:
    """Chunk raw US fetch results into Chunk objects."""
    from ingestion.chunker import chunk_concall, chunk_fundamentals, chunk_pdf_filing

    fundamentals, filings, transcripts = results
    meta = {"entity_id": entity_id, "jurisdiction": jurisdiction}
    all_chunks: list[Any] = []

    # Fundamentals
    if fundamentals is not None:
        try:
            all_chunks.extend(chunk_fundamentals(fundamentals, meta))
        except Exception as exc:
            errors.append(f"chunk_fundamentals: {exc}")

    # SEC filings (PDFs)
    if filings:
        for filing in filings:
            local_path = getattr(filing, "local_path", "")
            if local_path and Path(local_path).exists():
                try:
                    filing_meta = {
                        **meta,
                        "form_type": getattr(filing, "form_type", ""),
                        "filing_date": getattr(filing, "filing_date", ""),
                    }
                    all_chunks.extend(chunk_pdf_filing(Path(local_path), filing_meta))
                except Exception as exc:
                    errors.append(f"chunk_sec_filing: {exc}")

    # Transcripts (treat as concall-like text)
    if transcripts:
        for t in transcripts:
            text = getattr(t, "full_text", "")
            if text:
                t_meta = {
                    **meta,
                    "quarter": getattr(t, "quarter", ""),
                    "source": getattr(t, "source", ""),
                }
                try:
                    all_chunks.extend(chunk_concall(text, t_meta))
                except Exception as exc:
                    errors.append(f"chunk_transcript: {exc}")

    return all_chunks


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------


async def ingest_company(
    entity_id: str | None = None,
    query: str | None = None,
    sources: list[str] | None = None,
) -> IngestionReport:
    """Run the full ingestion pipeline for a company.

    Either entity_id or query must be provided. If query is given, it is
    resolved to an entity_id via lookup_company.

    Args:
        entity_id: Canonical entity identifier (e.g. "IN-NSE:RELIANCE").
        query: Free-text query to resolve (e.g. "Reliance", "AAPL").
        sources: Optional list of source types to ingest (not yet implemented).

    Returns:
        IngestionReport summarising the run.
    """
    from ingestion.embedder import embed_chunks
    from ingestion.lookup import lookup_company
    from storage.milvus_client import MilvusChunkStore
    from storage.sqlite_db import SQLiteDB

    started_at = datetime.now(UTC).isoformat()
    errors: list[str] = []

    # 1. Resolve entity
    if entity_id is None:
        if query is None:
            msg = "Either entity_id or query must be provided"
            raise ValueError(msg)
        entity_info = await lookup_company(query)
        if entity_info is None:
            return IngestionReport(
                entity_id="",
                started_at=started_at,
                finished_at=datetime.now(UTC).isoformat(),
                chunks_per_source={},
                total_chunks=0,
                errors=[f"Could not resolve entity for query: {query}"],
            )
        entity_id = entity_info.entity_id
    else:
        entity_info = await lookup_company(entity_id.split(":", 1)[-1])

    jurisdiction = ""
    if entity_info:
        jurisdiction = entity_info.jurisdiction

    # 2. Save to SQLite
    async with SQLiteDB() as db:
        if entity_info:
            await db.upsert_company(
                entity_id=entity_id,
                name=entity_info.name,
                jurisdiction=entity_info.jurisdiction,
                primary_exchange=entity_info.primary_exchange,
                isin=entity_info.isin,
                sector=entity_info.sector,
                bse_code=entity_info.bse_code,
            )

    # 3. Fetch + chunk by jurisdiction
    sem = asyncio.Semaphore(_SEM_LIMIT)
    is_indian = jurisdiction.startswith("IN")

    if is_indian:
        bse_code = entity_info.bse_code if entity_info else ""
        raw_results = await _fetch_indian_sources(entity_id, bse_code, sem, errors)
        all_chunks = _chunk_indian_results(raw_results, entity_id, jurisdiction, errors)
    else:
        raw_results = await _fetch_us_sources(entity_id, sem, errors)
        all_chunks = _chunk_us_results(raw_results, entity_id, jurisdiction, errors)

    # 4. Embed all chunks
    embedded_chunks: list[Any] = []
    if all_chunks:
        try:
            embedded_chunks = await embed_chunks(all_chunks)
        except Exception as exc:
            errors.append(f"embedding: {type(exc).__name__}: {exc}")

    # 5. Upsert to Milvus (clean re-ingestion)
    store = MilvusChunkStore()
    await store.create_collection_if_not_exists()
    await store.delete_by_entity(entity_id)

    if embedded_chunks:
        chunk_dicts = [c.model_dump() for c in embedded_chunks]
        try:
            await store.upsert(chunk_dicts)
        except Exception as exc:
            errors.append(f"milvus_upsert: {type(exc).__name__}: {exc}")

    # 6. Compute stats
    chunks_per_source: dict[str, int] = {}
    for c in all_chunks:
        st = c.source_type
        chunks_per_source[st] = chunks_per_source.get(st, 0) + 1

    total_chunks = len(all_chunks)
    finished_at = datetime.now(UTC).isoformat()

    # 7. Log to SQLite
    async with SQLiteDB() as db:
        await db.log_ingestion(
            entity_id=entity_id,
            started_at=started_at,
            finished_at=finished_at,
            total_chunks=total_chunks,
            chunks_per_source=chunks_per_source,
            errors=errors,
        )

    return IngestionReport(
        entity_id=entity_id,
        started_at=started_at,
        finished_at=finished_at,
        chunks_per_source=chunks_per_source,
        total_chunks=total_chunks,
        errors=errors,
    )
