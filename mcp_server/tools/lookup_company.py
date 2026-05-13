"""MCP tool: lookup_company — resolve a company name or ticker to a canonical entity."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "lookup_company",
    "Resolve a company name or ticker to a canonical entity identifier. Use this FIRST "
    "on every query before calling any other tool. Returns entity_id, name, jurisdiction, "
    "primary_exchange, and sector. If the query is ambiguous, returns top suggestions.",
    {"query": str},
)
async def lookup_company(args: dict[str, Any]) -> dict[str, Any]:
    """Resolve a company name or ticker to a canonical entity."""
    start = time.monotonic()
    query = args.get("query", "")
    error: str | None = None

    try:
        from ingestion.lookup import lookup_company as _lookup

        entity = await _lookup(query)

        if entity is None:
            result = {"error": "not_found", "query": query, "message": f"No match found for: {query}"}
            return _text_result(result)

        result = {
            "entity_id": entity.entity_id,
            "name": entity.name,
            "jurisdiction": entity.jurisdiction,
            "primary_exchange": entity.primary_exchange,
            "isin": entity.isin,
            "sector": entity.sector,
            "bse_code": entity.bse_code,
            "alternative_tickers": entity.alternative_tickers,
        }
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("lookup_company", args, {}, start, error)
