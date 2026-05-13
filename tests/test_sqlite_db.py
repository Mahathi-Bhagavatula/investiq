"""Tests for storage/sqlite_db.py — async SQLite wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from storage.sqlite_db import SQLiteDB


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _db(tmp_path: Path) -> SQLiteDB:
    return SQLiteDB(db_path=tmp_path / "test.db")


# ---------------------------------------------------------------------------
# Migration tests
# ---------------------------------------------------------------------------


async def test_migration_creates_tables(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        cursor = await db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        tables = [row[0] for row in await cursor.fetchall()]

    assert "companies" in tables
    assert "ingestion_log" in tables
    assert "conversations" in tables


async def test_migration_idempotent(tmp_path: Path) -> None:
    """Running migrations twice should not error."""
    db_path = tmp_path / "test.db"
    async with SQLiteDB(db_path):
        pass
    async with SQLiteDB(db_path):
        pass  # second connect — migrations re-run safely


# ---------------------------------------------------------------------------
# Company CRUD
# ---------------------------------------------------------------------------


async def test_upsert_company_insert(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        await db.upsert_company(
            entity_id="IN-NSE:RELIANCE",
            name="Reliance Industries",
            jurisdiction="IN-NSE",
            primary_exchange="NSE",
            isin="INE002A01018",
            sector="Oil & Gas",
            bse_code="500325",
        )
        row = await db.get_company("IN-NSE:RELIANCE")

    assert row is not None
    assert row["name"] == "Reliance Industries"
    assert row["jurisdiction"] == "IN-NSE"
    assert row["bse_code"] == "500325"


async def test_upsert_company_update(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        await db.upsert_company(
            entity_id="IN-NSE:TCS",
            name="Tata Consultancy Services",
            jurisdiction="IN-NSE",
        )
        await db.upsert_company(
            entity_id="IN-NSE:TCS",
            name="TCS Ltd",
            jurisdiction="IN-NSE",
            sector="IT Services",
        )
        row = await db.get_company("IN-NSE:TCS")

    assert row is not None
    assert row["name"] == "TCS Ltd"
    assert row["sector"] == "IT Services"


async def test_get_company_not_found(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        row = await db.get_company("NONEXISTENT")

    assert row is None


# ---------------------------------------------------------------------------
# Ingestion log
# ---------------------------------------------------------------------------


async def test_log_ingestion(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        log_id = await db.log_ingestion(
            entity_id="IN-NSE:RELIANCE",
            started_at="2025-01-01T00:00:00",
            finished_at="2025-01-01T00:05:00",
            total_chunks=42,
            chunks_per_source={"fundamentals": 1, "news": 10, "concall": 31},
            errors=["some warning"],
        )

    assert log_id > 0


async def test_get_latest_ingestion(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        await db.log_ingestion(
            entity_id="IN-NSE:TCS",
            started_at="2025-01-01T00:00:00",
            finished_at="2025-01-01T00:03:00",
            total_chunks=10,
            chunks_per_source={"fundamentals": 1},
            errors=[],
        )
        await db.log_ingestion(
            entity_id="IN-NSE:TCS",
            started_at="2025-01-02T00:00:00",
            finished_at="2025-01-02T00:04:00",
            total_chunks=20,
            chunks_per_source={"fundamentals": 1, "news": 5},
            errors=["timeout"],
        )
        latest = await db.get_latest_ingestion("IN-NSE:TCS")

    assert latest is not None
    assert latest["total_chunks"] == 20
    assert latest["chunks_per_source"] == {"fundamentals": 1, "news": 5}
    assert latest["errors"] == ["timeout"]


async def test_get_latest_ingestion_not_found(tmp_path: Path) -> None:
    async with _db(tmp_path) as db:
        latest = await db.get_latest_ingestion("NONEXISTENT")

    assert latest is None


# ---------------------------------------------------------------------------
# Context manager
# ---------------------------------------------------------------------------


async def test_conn_raises_outside_context() -> None:
    db = SQLiteDB()
    with pytest.raises(RuntimeError, match="not initialised"):
        _ = db.conn
