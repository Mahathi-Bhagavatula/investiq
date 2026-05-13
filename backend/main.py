"""FastAPI application — main entry point for the InvestIQ backend.

Lifespan initialises the orchestrator; CORS, route mounting, and a global
error handler are configured at module level.
"""

from __future__ import annotations

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from agent.runtime import InvestIQOrchestrator
from backend.models import HealthResponse
from backend.routes import companies, conversations, evals
from storage.sqlite_db import DEFAULT_DB_PATH

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Create a single orchestrator instance for the process lifetime."""
    app.state.orchestrator = InvestIQOrchestrator(db_path=DEFAULT_DB_PATH)
    app.state.db_path = DEFAULT_DB_PATH
    yield


app = FastAPI(
    title="InvestIQ",
    description="Agentic investment-research copilot API",
    version="0.1.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "https://investiq.vercel.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Route mounting
# ---------------------------------------------------------------------------

app.include_router(conversations.router, prefix="/api")
app.include_router(companies.router, prefix="/api")
app.include_router(evals.router, prefix="/api")


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(status="ok", version="0.1.0")


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    trace_id = str(uuid.uuid4())
    logger.error("Unhandled exception [trace_id=%s]: %s", trace_id, exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "trace_id": trace_id,
            "detail": str(exc),
        },
    )
