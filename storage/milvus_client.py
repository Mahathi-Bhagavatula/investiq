"""Milvus Lite client — embedded vector store at data/milvus.db.

Manages collections for document chunks with 1024-dim Voyage embeddings.
Handles collection creation, upsert, similarity search, and deletion.
All pymilvus calls are wrapped in asyncio.to_thread since pymilvus is sync.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

COLLECTION_NAME = "chunks"
EMBEDDING_DIM = 1024
DEFAULT_DB_PATH = Path("data/milvus.db")


class MilvusChunkStore:
    """Async wrapper around pymilvus.MilvusClient for chunk storage and search."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self._db_path = db_path
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is None:
            from pymilvus import MilvusClient

            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._client = MilvusClient(str(self._db_path))
        return self._client

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    async def create_collection_if_not_exists(self) -> None:
        """Create the chunks collection with schema if it doesn't already exist."""

        def _create() -> None:
            from pymilvus import CollectionSchema, DataType, FieldSchema

            client = self._ensure_client()
            if client.has_collection(COLLECTION_NAME):
                return

            fields = [
                FieldSchema("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64),
                FieldSchema("text", DataType.VARCHAR, max_length=65535),
                FieldSchema("token_count", DataType.INT32),
                FieldSchema("entity_id", DataType.VARCHAR, max_length=128),
                FieldSchema("source_type", DataType.VARCHAR, max_length=64),
                FieldSchema("source_metadata", DataType.JSON),
                FieldSchema("section_heading", DataType.VARCHAR, max_length=256),
                FieldSchema("jurisdiction", DataType.VARCHAR, max_length=16),
                FieldSchema("embedding", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM),
            ]

            schema = CollectionSchema(fields=fields, enable_dynamic_field=False)

            index_params = client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="FLAT",
                metric_type="COSINE",
            )

            client.create_collection(
                collection_name=COLLECTION_NAME,
                schema=schema,
                index_params=index_params,
            )

        await asyncio.to_thread(_create)

    # ------------------------------------------------------------------
    # Upsert
    # ------------------------------------------------------------------

    async def upsert(self, chunks: list[dict[str, Any]]) -> None:
        """Upsert chunk records into the collection.

        Each dict should have: chunk_id, text, token_count, entity_id,
        source_type, source_metadata, section_heading, jurisdiction, embedding.
        """
        if not chunks:
            return

        def _upsert() -> None:
            client = self._ensure_client()
            # Convert None section_heading to empty string for VARCHAR field
            clean = []
            for c in chunks:
                row = dict(c)
                if row.get("section_heading") is None:
                    row["section_heading"] = ""
                clean.append(row)
            client.upsert(collection_name=COLLECTION_NAME, data=clean)

        await asyncio.to_thread(_upsert)

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    async def search(
        self,
        query_embedding: list[float],
        filters: dict[str, str] | None = None,
        k: int = 8,
    ) -> list[dict[str, Any]]:
        """Search for similar chunks by embedding vector.

        Args:
            query_embedding: 1024-dim query vector.
            filters: Optional dict of field→value for filtering (e.g. entity_id, source_type).
            k: Number of results to return.

        Returns:
            List of dicts with chunk fields + distance score.
        """

        def _search() -> list[dict[str, Any]]:
            client = self._ensure_client()

            filter_expr = ""
            if filters:
                parts = []
                for field, value in filters.items():
                    parts.append(f'{field} == "{value}"')
                filter_expr = " and ".join(parts)

            results = client.search(
                collection_name=COLLECTION_NAME,
                data=[query_embedding],
                limit=k,
                output_fields=[
                    "chunk_id", "text", "token_count", "entity_id",
                    "source_type", "source_metadata", "section_heading",
                    "jurisdiction",
                ],
                filter=filter_expr if filter_expr else "",
            )

            hits: list[dict[str, Any]] = []
            for hit in results[0]:
                entry = dict(hit["entity"])
                entry["distance"] = hit["distance"]
                hits.append(entry)
            return hits

        return await asyncio.to_thread(_search)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    async def delete_by_entity(self, entity_id: str) -> None:
        """Delete all chunks for a given entity_id."""

        def _delete() -> None:
            client = self._ensure_client()
            client.delete(
                collection_name=COLLECTION_NAME,
                filter=f'entity_id == "{entity_id}"',
            )

        await asyncio.to_thread(_delete)

    # ------------------------------------------------------------------
    # Count
    # ------------------------------------------------------------------

    async def count_by_entity(self, entity_id: str) -> dict[str, int]:
        """Count chunks per source_type for a given entity_id.

        Returns:
            Dict mapping source_type → count.
        """

        def _count() -> dict[str, int]:
            client = self._ensure_client()
            results = client.query(
                collection_name=COLLECTION_NAME,
                filter=f'entity_id == "{entity_id}"',
                output_fields=["source_type"],
            )
            counts: dict[str, int] = {}
            for row in results:
                st = row.get("source_type", "unknown")
                counts[st] = counts.get(st, 0) + 1
            return counts

        return await asyncio.to_thread(_count)
