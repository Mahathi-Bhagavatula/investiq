"""Companies route — list, preview, and ingest companies.

GET  /companies/              — list all known companies
GET  /companies/{entity_id}/preview — company metadata + last ingestion
POST /companies/ingest        — trigger ingestion (SSE progress)
"""

from __future__ import annotations

import json
import logging

from fastapi import APIRouter, HTTPException, Request

from backend.models import (
    CompanyListResponse,
    CompanyPreview,
    CompanySummary,
    IngestRequest,
)
from backend.streaming import sse_stream_response
from storage.sqlite_db import SQLiteDB

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/companies", tags=["companies"])


def _get_db_path(request: Request):
    return request.app.state.db_path


@router.get("/", response_model=CompanyListResponse)
async def list_companies(request: Request, limit: int = 50) -> CompanyListResponse:
    """List known companies, newest-updated first."""
    async with SQLiteDB(_get_db_path(request)) as db:
        rows = await db.list_companies(limit=limit)
    return CompanyListResponse(
        companies=[
            CompanySummary(
                entity_id=r["entity_id"],
                name=r["name"],
                jurisdiction=r["jurisdiction"],
                primary_exchange=r["primary_exchange"],
                sector=r["sector"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]
    )


@router.get("/{entity_id:path}/preview", response_model=CompanyPreview)
async def company_preview(request: Request, entity_id: str) -> CompanyPreview:
    """Company metadata with the most recent ingestion summary."""
    async with SQLiteDB(_get_db_path(request)) as db:
        company = await db.get_company(entity_id)
        if company is None:
            raise HTTPException(status_code=404, detail=f"Company {entity_id} not found")
        ingestion = await db.get_latest_ingestion(entity_id)

    return CompanyPreview(
        entity_id=company["entity_id"],
        name=company["name"],
        jurisdiction=company["jurisdiction"],
        primary_exchange=company["primary_exchange"],
        sector=company["sector"],
        isin=company["isin"],
        bse_code=company["bse_code"],
        last_ingestion=ingestion,
    )


@router.post("/ingest")
async def ingest_company_endpoint(request: Request, body: IngestRequest):
    """Trigger company ingestion. Returns an SSE stream with progress."""
    from agent.runtime import ConversationEvent, ErrorEvent, ResultEvent, TextEvent

    async def _ingest_events():
        from ingestion.pipeline import ingest_company

        yield TextEvent(text=f"Ingestion started for {body.entity_id}")

        try:
            report = await ingest_company(entity_id=body.entity_id)
            yield TextEvent(
                text=json.dumps(report.model_dump(), default=str),
                agent_name="ingestion",
            )
            yield ResultEvent(
                session_id="",
                cost_usd=0.0,
                num_turns=0,
                duration_ms=0,
                stop_reason="completed",
            )
        except Exception as exc:
            logger.error("Ingestion failed: %s", exc, exc_info=True)
            yield ErrorEvent(message=str(exc), is_fatal=True)

    return await sse_stream_response(request, _ingest_events())
