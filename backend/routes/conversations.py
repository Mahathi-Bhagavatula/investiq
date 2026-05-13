"""Conversations route — create, message (SSE), get, list, delete.

POST   /conversations/                       — create a new conversation
POST   /conversations/{conversation_id}/messages — send message (SSE stream)
GET    /conversations/{conversation_id}       — full conversation detail
GET    /conversations/                        — list recent conversations
DELETE /conversations/{conversation_id}       — soft-delete
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from agent.runtime import InvestIQOrchestrator
from backend.models import (
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationSummaryResponse,
    CreateConversationRequest,
    CreateConversationResponse,
    DeleteConversationResponse,
    SendMessageRequest,
    WorkflowStateResponse,
)
from backend.streaming import sse_stream_response
from storage.sqlite_db import SQLiteDB

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/conversations", tags=["conversations"])


def _get_orchestrator(request: Request) -> InvestIQOrchestrator:
    return request.app.state.orchestrator


@router.post("/", response_model=CreateConversationResponse)
async def create_conversation(
    request: Request,
    body: CreateConversationRequest,
) -> CreateConversationResponse:
    """Create a new conversation, optionally pre-seeded with an entity_id."""
    orch = _get_orchestrator(request)
    conversation_id = await orch.start_conversation(entity_id=body.entity_id)
    return CreateConversationResponse(conversation_id=conversation_id)


@router.post("/{conversation_id}/messages")
async def send_message(
    request: Request,
    conversation_id: str,
    body: SendMessageRequest,
):
    """Send a user message and stream agent events back via SSE."""
    orch = _get_orchestrator(request)

    # Validate conversation exists
    detail = await orch.get_conversation(conversation_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    event_iterator = orch.send_user_message(
        conversation_id=conversation_id,
        message=body.message,
        with_opinion=body.with_opinion,
    )
    return await sse_stream_response(request, event_iterator)


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
async def get_conversation(
    request: Request,
    conversation_id: str,
) -> ConversationDetailResponse:
    """Fetch full conversation detail."""
    orch = _get_orchestrator(request)
    detail = await orch.get_conversation(conversation_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    return ConversationDetailResponse(
        conversation_id=detail.conversation_id,
        entity_id=detail.entity_id,
        created_at=detail.created_at,
        updated_at=detail.updated_at,
        messages=detail.messages,
        brief_context=detail.brief_context,
        cached_tool_results=detail.cached_tool_results,
        workflow_state=WorkflowStateResponse(
            stage=detail.workflow_state.stage,
            intake_result=detail.workflow_state.intake_result,
            lookup_result=detail.workflow_state.lookup_result,
            specialist_results=detail.workflow_state.specialist_results,
            final_brief=detail.workflow_state.final_brief,
        ),
    )


@router.get("/", response_model=ConversationListResponse)
async def list_conversations(
    request: Request,
    limit: int = 20,
) -> ConversationListResponse:
    """List recent conversations."""
    orch = _get_orchestrator(request)
    summaries = await orch.list_conversations(limit=limit)
    return ConversationListResponse(
        conversations=[
            ConversationSummaryResponse(
                conversation_id=s.conversation_id,
                entity_id=s.entity_id,
                created_at=s.created_at,
                updated_at=s.updated_at,
            )
            for s in summaries
        ]
    )


@router.delete("/{conversation_id}", response_model=DeleteConversationResponse)
async def delete_conversation(
    request: Request,
    conversation_id: str,
) -> DeleteConversationResponse:
    """Soft-delete a conversation."""
    db_path = request.app.state.db_path
    async with SQLiteDB(db_path) as db:
        deleted = await db.soft_delete_conversation(conversation_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Conversation not found")
    return DeleteConversationResponse(deleted=True)
