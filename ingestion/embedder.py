"""Embedding client — wraps Voyage AI voyage-3-large (1024 dim).

Handles batching, retry logic with exponential backoff, and provides
both document-embedding and query-embedding interfaces.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from pydantic import BaseModel

from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)

VOYAGE_MODEL = "voyage-3-large"
BATCH_SIZE = 128
MAX_RETRIES = 3
EMBEDDING_DIM = 1024


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class ChunkWithEmbedding(BaseModel, frozen=True):
    """A Chunk with its embedding vector attached."""

    chunk_id: str
    text: str
    token_count: int
    entity_id: str
    source_type: str
    source_metadata: dict[str, Any]
    section_heading: str | None = None
    jurisdiction: str = ""
    embedding: list[float]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_client() -> Any:
    import voyageai

    api_key = os.environ.get("VOYAGE_API_KEY")
    if not api_key:
        msg = "VOYAGE_API_KEY environment variable is not set"
        raise ValueError(msg)
    return voyageai.AsyncClient(api_key=api_key)


async def _embed_batch_with_retry(
    client: Any,
    texts: list[str],
    input_type: str,
) -> list[list[float]]:
    """Embed a single batch with exponential backoff on rate-limit (429) errors."""
    for attempt in range(MAX_RETRIES):
        try:
            result = await client.embed(texts, model=VOYAGE_MODEL, input_type=input_type)
            return result.embeddings
        except Exception as exc:
            is_rate_limit = "429" in str(exc) or "rate" in str(exc).lower()
            if is_rate_limit and attempt < MAX_RETRIES - 1:
                wait = 2**attempt  # 1s, 2s, 4s
                logger.warning(
                    "Rate-limited (attempt %d/%d), retrying in %ds: %s",
                    attempt + 1, MAX_RETRIES, wait, exc,
                )
                await asyncio.sleep(wait)
            else:
                raise


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def embed_chunks(
    chunks: list[Chunk],
    input_type: str = "document",
) -> list[ChunkWithEmbedding]:
    """Embed a list of Chunks using Voyage AI, returning ChunkWithEmbedding objects.

    Batches requests in groups of 128 to stay within API limits.
    Retries on 429 rate-limit errors with exponential backoff.
    """
    if not chunks:
        return []

    client = _get_client()
    texts = [c.text for c in chunks]

    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        embeddings = await _embed_batch_with_retry(client, batch, input_type)
        all_embeddings.extend(embeddings)

    results: list[ChunkWithEmbedding] = []
    for chunk, embedding in zip(chunks, all_embeddings):
        results.append(ChunkWithEmbedding(
            **chunk.model_dump(),
            embedding=embedding,
        ))

    return results


async def embed_query(query: str) -> list[float]:
    """Embed a single query string for similarity search."""
    client = _get_client()
    result = await client.embed([query], model=VOYAGE_MODEL, input_type="query")
    return result.embeddings[0]
