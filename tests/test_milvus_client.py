"""Tests for storage/milvus_client.py — Milvus Lite vector store.

Uses real Milvus Lite (embedded) with tmp_path for isolation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from pathlib import Path

from storage.milvus_client import MilvusChunkStore

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk_dict(
    chunk_id: str,
    entity_id: str = "IN-NSE:RELIANCE",
    source_type: str = "test",
    text: str = "sample text",
    embedding: list[float] | None = None,
) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "token_count": 5,
        "entity_id": entity_id,
        "source_type": source_type,
        "source_metadata": {"key": "value"},
        "section_heading": "",
        "jurisdiction": "IN-NSE",
        "embedding": embedding or [0.1] * 1024,
    }


@pytest.fixture
async def store(tmp_path: Path) -> MilvusChunkStore:
    s = MilvusChunkStore(db_path=tmp_path / "test_milvus.db")
    await s.create_collection_if_not_exists()
    return s


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


async def test_create_collection(store: MilvusChunkStore) -> None:
    """Collection creation should be idempotent."""
    # Second call should not raise
    await store.create_collection_if_not_exists()


async def test_upsert_and_search(store: MilvusChunkStore) -> None:
    """Insert chunks and verify they can be found via search."""
    chunks = [
        _make_chunk_dict("c1", text="Reliance reported strong Q3 revenue"),
        _make_chunk_dict("c2", text="TCS saw margin improvement"),
    ]
    await store.upsert(chunks)

    results = await store.search(query_embedding=[0.1] * 1024, k=5)
    assert len(results) >= 1
    # All results should have expected fields
    for r in results:
        assert "chunk_id" in r
        assert "text" in r
        assert "distance" in r


async def test_search_with_filters(store: MilvusChunkStore) -> None:
    """Filtered search should only return matching entity."""
    chunks = [
        _make_chunk_dict("c1", entity_id="IN-NSE:RELIANCE", text="Reliance data"),
        _make_chunk_dict("c2", entity_id="IN-NSE:TCS", text="TCS data"),
    ]
    await store.upsert(chunks)

    results = await store.search(
        query_embedding=[0.1] * 1024,
        filters={"entity_id": "IN-NSE:TCS"},
        k=5,
    )

    assert len(results) >= 1
    for r in results:
        assert r["entity_id"] == "IN-NSE:TCS"


async def test_delete_by_entity(store: MilvusChunkStore) -> None:
    """Delete should remove all chunks for the given entity."""
    chunks = [
        _make_chunk_dict("c1", entity_id="IN-NSE:RELIANCE"),
        _make_chunk_dict("c2", entity_id="IN-NSE:TCS"),
    ]
    await store.upsert(chunks)
    await store.delete_by_entity("IN-NSE:RELIANCE")

    counts = await store.count_by_entity("IN-NSE:RELIANCE")
    assert sum(counts.values()) == 0

    tcs_counts = await store.count_by_entity("IN-NSE:TCS")
    assert sum(tcs_counts.values()) >= 1


async def test_count_by_entity(store: MilvusChunkStore) -> None:
    """Count should break down by source_type."""
    chunks = [
        _make_chunk_dict("c1", source_type="news"),
        _make_chunk_dict("c2", source_type="news"),
        _make_chunk_dict("c3", source_type="concall"),
    ]
    await store.upsert(chunks)

    counts = await store.count_by_entity("IN-NSE:RELIANCE")
    assert counts.get("news", 0) == 2
    assert counts.get("concall", 0) == 1


async def test_upsert_empty(store: MilvusChunkStore) -> None:
    """Upserting empty list should not error."""
    await store.upsert([])
