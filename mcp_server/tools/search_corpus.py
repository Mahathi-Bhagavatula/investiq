"""MCP tool: search_corpus — semantic search over ingested document chunks."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "search_corpus",
    "Semantic search over the ingested document corpus for a company — filings, "
    "transcripts, news articles. Use when you need specific factual context or direct "
    "quotes from source documents. Returns top-k chunks ranked by relevance with "
    "citations and source metadata. Requires data to have been ingested for the entity "
    "via the ingestion pipeline.",
    {"query": str, "entity_id": str, "source_types": list, "k": int},
)
async def search_corpus(args: dict[str, Any]) -> dict[str, Any]:
    """Semantic search over ingested chunks."""
    start = time.monotonic()
    query = args.get("query", "")
    entity_id = args.get("entity_id", "")
    source_types = args.get("source_types")
    k = args.get("k", 8)
    error: str | None = None

    try:
        from ingestion.embedder import embed_query
        from storage.milvus_client import MilvusChunkStore

        query_embedding = await embed_query(query)

        store = MilvusChunkStore()

        filters: dict[str, str] = {}
        if entity_id:
            filters["entity_id"] = entity_id

        # If source_types filter is provided, search per type and merge
        if source_types:
            all_hits: list[dict[str, Any]] = []
            for st in source_types:
                st_filters = {**filters, "source_type": st}
                hits = await store.search(query_embedding, filters=st_filters, k=k)
                all_hits.extend(hits)
            # Re-sort by distance and take top k
            all_hits.sort(key=lambda h: h.get("distance", 0), reverse=True)
            all_hits = all_hits[:k]
        else:
            all_hits = await store.search(query_embedding, filters=filters or None, k=k)

        chunks_out: list[dict[str, Any]] = []
        for hit in all_hits:
            chunks_out.append({
                "chunk_id": hit.get("chunk_id", ""),
                "text": hit.get("text", ""),
                "source_type": hit.get("source_type", ""),
                "source_metadata": hit.get("source_metadata", {}),
                "section_heading": hit.get("section_heading", ""),
                "score": hit.get("distance", 0),
            })

        result = {
            "query": query,
            "entity_id": entity_id,
            "chunks": chunks_out,
            "total_count": len(chunks_out),
        }
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("search_corpus", args, {}, start, error)
