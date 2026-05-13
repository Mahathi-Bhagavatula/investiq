"""Tests for the FastAPI backend — routes, streaming, error handling.

Uses httpx.AsyncClient with ASGITransport against the real FastAPI app,
with mocked orchestrator and a temporary SQLite database.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from httpx import ASGITransport, AsyncClient

from agent.runtime import (
    ConversationDetail,
    ConversationSummary,
    ResultEvent,
    TextEvent,
    WorkflowState,
)
from backend.main import app
from storage.sqlite_db import SQLiteDB


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def mock_orchestrator():
    """AsyncMock orchestrator with sensible defaults."""
    orch = AsyncMock()
    orch.start_conversation.return_value = "test-conv-id-1234"

    async def _send_message(conversation_id, message, with_opinion=False):
        yield TextEvent(text="Hello from the agent")
        yield ResultEvent(
            session_id=conversation_id,
            cost_usd=0.01,
            num_turns=1,
            duration_ms=500,
            stop_reason="end_turn",
        )

    orch.send_user_message = _send_message

    orch.list_conversations.return_value = [
        ConversationSummary(
            conversation_id="conv-1",
            entity_id="IN-NSE:RELIANCE",
            created_at="2025-01-01T00:00:00",
            updated_at="2025-01-01T00:00:00",
        ),
    ]

    orch.get_conversation.return_value = ConversationDetail(
        conversation_id="conv-1",
        entity_id="IN-NSE:RELIANCE",
        created_at="2025-01-01T00:00:00",
        updated_at="2025-01-01T00:00:00",
        messages=[{"role": "user", "content": "hello"}],
        brief_context="A research brief...",
        cached_tool_results={},
        workflow_state=WorkflowState(stage="complete"),
    )

    return orch


@pytest.fixture()
async def client(mock_orchestrator, tmp_path: Path):
    """httpx AsyncClient wired to the app with test DB and mock orchestrator."""
    db_path = tmp_path / "test.db"

    # Initialise DB with migrations
    async with SQLiteDB(db_path) as db:
        pass  # migrations run on __aenter__

    app.state.orchestrator = mock_orchestrator
    app.state.db_path = db_path

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


async def test_health(client: AsyncClient):
    resp = await client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


async def test_create_conversation(client: AsyncClient):
    resp = await client.post("/api/conversations/", json={"entity_id": ""})
    assert resp.status_code == 200
    data = resp.json()
    assert "conversation_id" in data
    assert data["conversation_id"] == "test-conv-id-1234"


async def test_list_conversations(client: AsyncClient):
    resp = await client.get("/api/conversations/")
    assert resp.status_code == 200
    data = resp.json()
    assert "conversations" in data
    assert len(data["conversations"]) == 1
    assert data["conversations"][0]["conversation_id"] == "conv-1"


async def test_get_conversation(client: AsyncClient):
    resp = await client.get("/api/conversations/conv-1")
    assert resp.status_code == 200
    data = resp.json()
    assert data["conversation_id"] == "conv-1"
    assert data["entity_id"] == "IN-NSE:RELIANCE"
    assert data["workflow_state"]["stage"] == "complete"


async def test_get_conversation_not_found(client: AsyncClient, mock_orchestrator):
    mock_orchestrator.get_conversation.return_value = None
    resp = await client.get("/api/conversations/nonexistent")
    assert resp.status_code == 404


async def test_send_message_sse(client: AsyncClient):
    resp = await client.post(
        "/api/conversations/conv-1/messages",
        json={"message": "brief on RELIANCE"},
    )
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]


async def test_delete_conversation(client: AsyncClient, tmp_path: Path):
    # Seed a real conversation row for soft-delete
    db_path = tmp_path / "test.db"
    async with SQLiteDB(db_path) as db:
        await db.create_conversation("del-conv-1", entity_id="IN-NSE:TCS")

    resp = await client.delete("/api/conversations/del-conv-1")
    assert resp.status_code == 200
    assert resp.json()["deleted"] is True


async def test_delete_conversation_not_found(client: AsyncClient):
    resp = await client.delete("/api/conversations/no-such-id")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Companies
# ---------------------------------------------------------------------------


async def test_list_companies(client: AsyncClient, tmp_path: Path):
    # Seed a company row
    db_path = tmp_path / "test.db"
    async with SQLiteDB(db_path) as db:
        await db.upsert_company(
            entity_id="IN-NSE:RELIANCE",
            name="Reliance Industries",
            jurisdiction="IN-NSE",
            primary_exchange="NSE",
            sector="Energy",
        )

    resp = await client.get("/api/companies/")
    assert resp.status_code == 200
    data = resp.json()
    assert "companies" in data
    assert len(data["companies"]) >= 1
    assert data["companies"][0]["entity_id"] == "IN-NSE:RELIANCE"


async def test_company_preview(client: AsyncClient, tmp_path: Path):
    db_path = tmp_path / "test.db"
    async with SQLiteDB(db_path) as db:
        await db.upsert_company(
            entity_id="IN-NSE:TCS",
            name="TCS",
            jurisdiction="IN-NSE",
            primary_exchange="NSE",
            sector="IT",
        )

    resp = await client.get("/api/companies/IN-NSE:TCS/preview")
    assert resp.status_code == 200
    data = resp.json()
    assert data["entity_id"] == "IN-NSE:TCS"
    assert data["name"] == "TCS"


async def test_company_preview_not_found(client: AsyncClient):
    resp = await client.get("/api/companies/FAKE:COMPANY/preview")
    assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


async def test_evals_latest(client: AsyncClient, tmp_path: Path):
    reports_dir = tmp_path / "evals" / "reports"
    reports_dir.mkdir(parents=True)
    latest = reports_dir / "latest.json"
    latest.write_text(json.dumps({
        "run_id": "run-1",
        "run_timestamp": "2025-01-01T00:00:00",
        "total": 10,
        "passed": 8,
        "failed": 2,
        "pass_rate": 0.8,
    }))

    with patch("backend.routes.evals._REPORTS_DIR", reports_dir):
        resp = await client.get("/api/evals/latest")
    assert resp.status_code == 200
    data = resp.json()
    assert data["run_id"] == "run-1"
    assert data["total"] == 10


async def test_evals_latest_not_found(client: AsyncClient, tmp_path: Path):
    empty_dir = tmp_path / "evals_empty" / "reports"
    empty_dir.mkdir(parents=True)

    with patch("backend.routes.evals._REPORTS_DIR", empty_dir):
        resp = await client.get("/api/evals/latest")
    assert resp.status_code == 404


async def test_evals_history(client: AsyncClient, tmp_path: Path):
    reports_dir = tmp_path / "evals" / "reports"
    history_dir = reports_dir / "history"
    history_dir.mkdir(parents=True)

    for i in range(3):
        (history_dir / f"2025010{i}_120000.json").write_text(json.dumps({
            "run_id": f"run-{i}",
            "run_timestamp": f"2025-01-0{i}T12:00:00",
            "total": 10,
            "passed": 7 + i,
            "failed": 3 - i,
            "pass_rate": (7 + i) / 10,
        }))

    with patch("backend.routes.evals._REPORTS_DIR", reports_dir):
        resp = await client.get("/api/evals/history")
    assert resp.status_code == 200
    data = resp.json()
    assert "reports" in data
    assert len(data["reports"]) == 3
