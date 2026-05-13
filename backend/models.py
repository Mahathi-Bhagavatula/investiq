"""Pydantic request/response models for the InvestIQ API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str
    version: str


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ErrorResponse(BaseModel):
    error: str
    trace_id: str = ""
    detail: str = ""


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


class CreateConversationRequest(BaseModel):
    entity_id: str = ""


class CreateConversationResponse(BaseModel):
    conversation_id: str


class SendMessageRequest(BaseModel):
    message: str
    with_opinion: bool = False


class WorkflowStateResponse(BaseModel):
    stage: str
    intake_result: dict[str, Any] | None = None
    lookup_result: dict[str, Any] | None = None
    specialist_results: dict[str, str] = {}
    final_brief: str | None = None


class ConversationDetailResponse(BaseModel):
    conversation_id: str
    entity_id: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]]
    brief_context: str
    cached_tool_results: dict[str, Any]
    workflow_state: WorkflowStateResponse


class ConversationSummaryResponse(BaseModel):
    conversation_id: str
    entity_id: str
    created_at: str
    updated_at: str


class ConversationListResponse(BaseModel):
    conversations: list[ConversationSummaryResponse]


class DeleteConversationResponse(BaseModel):
    deleted: bool


# ---------------------------------------------------------------------------
# Companies
# ---------------------------------------------------------------------------


class CompanySummary(BaseModel):
    entity_id: str
    name: str
    jurisdiction: str
    primary_exchange: str
    sector: str
    updated_at: str


class CompanyListResponse(BaseModel):
    companies: list[CompanySummary]


class CompanyPreview(BaseModel):
    entity_id: str
    name: str
    jurisdiction: str
    primary_exchange: str
    sector: str
    isin: str = ""
    bse_code: str = ""
    last_ingestion: dict[str, Any] | None = None


class IngestRequest(BaseModel):
    entity_id: str


# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


class EvalReportSummary(BaseModel):
    run_id: str
    run_timestamp: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_latency_s: float = 0.0
    total_cost_usd: float = 0.0
    regression_critical_failures: list[str] = []


class EvalHistoryResponse(BaseModel):
    reports: list[EvalReportSummary]
