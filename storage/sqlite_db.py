"""SQLite database — structured storage via aiosqlite.

Tables:
- companies: resolved entities with metadata
- ingestion_log: tracks each ingestion run per entity
- conversations: session state for follow-up Q&A

Migrations use CREATE TABLE IF NOT EXISTS on startup.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = Path("data/investiq.db")


class SQLiteDB:
    """Async SQLite wrapper with auto-migration on first connect."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> SQLiteDB:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self._db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._run_migrations()
        return self

    async def __aexit__(self, *exc: object) -> None:
        if self._conn:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            msg = "SQLiteDB not initialised — use 'async with SQLiteDB() as db:'"
            raise RuntimeError(msg)
        return self._conn

    # ------------------------------------------------------------------
    # Migrations
    # ------------------------------------------------------------------

    async def _run_migrations(self) -> None:
        await self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS companies (
                entity_id   TEXT PRIMARY KEY,
                name        TEXT NOT NULL,
                jurisdiction TEXT NOT NULL,
                primary_exchange TEXT NOT NULL DEFAULT '',
                isin        TEXT NOT NULL DEFAULT '',
                sector      TEXT NOT NULL DEFAULT '',
                bse_code    TEXT NOT NULL DEFAULT '',
                created_at  TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE TABLE IF NOT EXISTS ingestion_log (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                entity_id       TEXT NOT NULL,
                started_at      TEXT NOT NULL,
                finished_at     TEXT NOT NULL DEFAULT '',
                total_chunks    INTEGER NOT NULL DEFAULT 0,
                chunks_per_source TEXT NOT NULL DEFAULT '{}',
                errors          TEXT NOT NULL DEFAULT '[]'
            );

            CREATE TABLE IF NOT EXISTS conversations (
                session_id          TEXT PRIMARY KEY,
                entity_id           TEXT NOT NULL DEFAULT '',
                created_at          TEXT NOT NULL DEFAULT (datetime('now')),
                updated_at          TEXT NOT NULL DEFAULT (datetime('now')),
                messages            TEXT NOT NULL DEFAULT '[]',
                brief_context       TEXT NOT NULL DEFAULT '',
                cached_tool_results TEXT NOT NULL DEFAULT '{}',
                state_json          TEXT NOT NULL DEFAULT '{}'
            );
        """)
        await self.conn.commit()

        # Incremental migration: add state_json to pre-existing tables
        cursor = await self.conn.execute("PRAGMA table_info(conversations)")
        columns = {row[1] for row in await cursor.fetchall()}
        if "state_json" not in columns:
            await self.conn.execute(
                "ALTER TABLE conversations ADD COLUMN state_json TEXT NOT NULL DEFAULT '{}'"
            )
            await self.conn.commit()

        # Incremental migration: add deleted_at for soft-delete
        if "deleted_at" not in columns:
            await self.conn.execute(
                "ALTER TABLE conversations ADD COLUMN deleted_at TEXT DEFAULT NULL"
            )
            await self.conn.commit()

    # ------------------------------------------------------------------
    # Companies
    # ------------------------------------------------------------------

    async def upsert_company(
        self,
        entity_id: str,
        name: str,
        jurisdiction: str,
        primary_exchange: str = "",
        isin: str = "",
        sector: str = "",
        bse_code: str = "",
    ) -> None:
        now = datetime.now(UTC).isoformat()
        await self.conn.execute(
            """
            INSERT INTO companies (entity_id, name, jurisdiction, primary_exchange,
                                   isin, sector, bse_code, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(entity_id) DO UPDATE SET
                name = excluded.name,
                jurisdiction = excluded.jurisdiction,
                primary_exchange = excluded.primary_exchange,
                isin = excluded.isin,
                sector = excluded.sector,
                bse_code = excluded.bse_code,
                updated_at = excluded.updated_at
            """,
            (entity_id, name, jurisdiction, primary_exchange, isin, sector, bse_code, now, now),
        )
        await self.conn.commit()

    async def get_company(self, entity_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            "SELECT * FROM companies WHERE entity_id = ?", (entity_id,)
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        return dict(row)

    async def list_companies(self, limit: int = 50) -> list[dict[str, Any]]:
        """List companies, newest-updated first."""
        cursor = await self.conn.execute(
            "SELECT * FROM companies ORDER BY updated_at DESC LIMIT ?", (limit,),
        )
        return [dict(row) for row in await cursor.fetchall()]

    # ------------------------------------------------------------------
    # Ingestion log
    # ------------------------------------------------------------------

    async def log_ingestion(
        self,
        entity_id: str,
        started_at: str,
        finished_at: str,
        total_chunks: int,
        chunks_per_source: dict[str, int],
        errors: list[str],
    ) -> int:
        cursor = await self.conn.execute(
            """
            INSERT INTO ingestion_log
                (entity_id, started_at, finished_at, total_chunks, chunks_per_source, errors)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                entity_id,
                started_at,
                finished_at,
                total_chunks,
                json.dumps(chunks_per_source),
                json.dumps(errors),
            ),
        )
        await self.conn.commit()
        return cursor.lastrowid or 0

    async def get_latest_ingestion(self, entity_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute(
            """
            SELECT * FROM ingestion_log
            WHERE entity_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (entity_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        result = dict(row)
        result["chunks_per_source"] = json.loads(result["chunks_per_source"])
        result["errors"] = json.loads(result["errors"])
        return result

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    async def create_conversation(
        self,
        session_id: str,
        entity_id: str = "",
    ) -> None:
        """Insert a new conversation row."""
        now = datetime.now(UTC).isoformat()
        await self.conn.execute(
            """
            INSERT INTO conversations (session_id, entity_id, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, entity_id, now, now),
        )
        await self.conn.commit()

    async def get_conversation(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a conversation by session_id, with JSON fields decoded."""
        cursor = await self.conn.execute(
            "SELECT * FROM conversations WHERE session_id = ? AND deleted_at IS NULL",
            (session_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            return None
        result = dict(row)
        result["messages"] = json.loads(result["messages"])
        result["cached_tool_results"] = json.loads(result["cached_tool_results"])
        result["state_json"] = json.loads(result.get("state_json") or "{}")
        return result

    async def update_conversation(self, session_id: str, **fields: Any) -> None:
        """Update one or more fields on an existing conversation.

        JSON-serialisable values (messages, cached_tool_results, state_json)
        should be passed as Python objects — they are serialised here.
        """
        if not fields:
            return

        fields["updated_at"] = datetime.now(UTC).isoformat()

        # Serialise dict/list values to JSON text
        for key in ("messages", "cached_tool_results", "state_json"):
            if key in fields and not isinstance(fields[key], str):
                fields[key] = json.dumps(fields[key], default=str)

        set_clause = ", ".join(f"{k} = ?" for k in fields)
        values = list(fields.values()) + [session_id]
        await self.conn.execute(
            f"UPDATE conversations SET {set_clause} WHERE session_id = ?",  # noqa: S608
            values,
        )
        await self.conn.commit()

    async def soft_delete_conversation(self, session_id: str) -> bool:
        """Soft-delete a conversation by setting deleted_at. Returns True if a row was updated."""
        now = datetime.now(UTC).isoformat()
        cursor = await self.conn.execute(
            "UPDATE conversations SET deleted_at = ?, updated_at = ? "
            "WHERE session_id = ? AND deleted_at IS NULL",
            (now, now, session_id),
        )
        await self.conn.commit()
        return cursor.rowcount > 0

    async def list_conversations(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent conversations, newest first (excludes soft-deleted)."""
        cursor = await self.conn.execute(
            """
            SELECT session_id, entity_id, created_at, updated_at
            FROM conversations
            WHERE deleted_at IS NULL
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (limit,),
        )
        rows = await cursor.fetchall()
        return [dict(row) for row in rows]
