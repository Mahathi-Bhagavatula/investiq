"""Tests for ingestion/embedder.py — Voyage AI embedding client."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from ingestion.chunker import Chunk
from ingestion.embedder import (
    BATCH_SIZE,
    ChunkWithEmbedding,
    embed_chunks,
    embed_query,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"chunk-{i}",
        text=f"Test chunk number {i}",
        token_count=5,
        entity_id="TEST",
        source_type="test",
        source_metadata={},
    )


def _mock_embeddings(n: int) -> list[list[float]]:
    return [[0.1] * 1024 for _ in range(n)]


class MockEmbedResult:
    def __init__(self, embeddings: list[list[float]]) -> None:
        self.embeddings = embeddings


# ---------------------------------------------------------------------------
# embed_chunks tests
# ---------------------------------------------------------------------------


@patch.dict("os.environ", {"VOYAGE_API_KEY": "test-key"})
@patch("ingestion.embedder.voyageai", create=True)
async def test_embed_chunks_basic(mock_voyage: MagicMock) -> None:
    """Basic embedding of a few chunks."""
    import ingestion.embedder as mod

    mock_client = AsyncMock()
    mock_client.embed = AsyncMock(return_value=MockEmbedResult(_mock_embeddings(3)))

    with patch.object(mod, "_get_client", return_value=mock_client):
        chunks = [_make_chunk(i) for i in range(3)]
        result = await embed_chunks(chunks)

    assert len(result) == 3
    assert all(isinstance(r, ChunkWithEmbedding) for r in result)
    assert len(result[0].embedding) == 1024
    mock_client.embed.assert_called_once()


@patch.dict("os.environ", {"VOYAGE_API_KEY": "test-key"})
async def test_embed_chunks_batching() -> None:
    """200 chunks should produce 2 batch calls (ceil(200/128))."""
    import ingestion.embedder as mod

    mock_client = AsyncMock()
    # First batch: 128 chunks, second batch: 72 chunks
    mock_client.embed = AsyncMock(
        side_effect=[
            MockEmbedResult(_mock_embeddings(128)),
            MockEmbedResult(_mock_embeddings(72)),
        ]
    )

    with patch.object(mod, "_get_client", return_value=mock_client):
        chunks = [_make_chunk(i) for i in range(200)]
        result = await embed_chunks(chunks)

    assert len(result) == 200
    assert mock_client.embed.call_count == 2


@patch.dict("os.environ", {"VOYAGE_API_KEY": "test-key"})
async def test_embed_chunks_retry_on_429() -> None:
    """Rate-limited call should retry with exponential backoff."""
    import ingestion.embedder as mod

    mock_client = AsyncMock()
    mock_client.embed = AsyncMock(
        side_effect=[
            Exception("429 rate limit exceeded"),
            MockEmbedResult(_mock_embeddings(2)),
        ]
    )

    with patch.object(mod, "_get_client", return_value=mock_client):
        with patch("ingestion.embedder.asyncio.sleep", new_callable=AsyncMock):
            chunks = [_make_chunk(i) for i in range(2)]
            result = await embed_chunks(chunks)

    assert len(result) == 2
    assert mock_client.embed.call_count == 2


async def test_embed_chunks_empty() -> None:
    """Empty input should return empty output without API call."""
    result = await embed_chunks([])
    assert result == []


async def test_embed_chunks_missing_api_key() -> None:
    """Missing VOYAGE_API_KEY should raise ValueError."""
    import os
    with patch.dict(os.environ, {}, clear=True):
        # Remove VOYAGE_API_KEY if present
        os.environ.pop("VOYAGE_API_KEY", None)
        chunks = [_make_chunk(0)]
        with pytest.raises(ValueError, match="VOYAGE_API_KEY"):
            await embed_chunks(chunks)


# ---------------------------------------------------------------------------
# embed_query tests
# ---------------------------------------------------------------------------


@patch.dict("os.environ", {"VOYAGE_API_KEY": "test-key"})
async def test_embed_query_uses_query_input_type() -> None:
    """embed_query should use input_type='query'."""
    import ingestion.embedder as mod

    mock_client = AsyncMock()
    mock_client.embed = AsyncMock(return_value=MockEmbedResult(_mock_embeddings(1)))

    with patch.object(mod, "_get_client", return_value=mock_client):
        result = await embed_query("test query")

    assert len(result) == 1024
    mock_client.embed.assert_called_once_with(
        ["test query"], model="voyage-3-large", input_type="query"
    )
