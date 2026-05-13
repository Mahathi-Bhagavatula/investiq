"""MCP tool: fetch_peers — peer companies in the same industry."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "fetch_peers",
    "Fetch peer companies in the same industry for side-by-side comparison. Returns top "
    "peers with their key metrics: market cap, P/E ratio, ROCE, and sales growth.",
    {"entity_id": str, "k": int},
)
async def fetch_peers(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch peer comparison data for a company."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    k = args.get("k", 5)
    error: str | None = None

    try:
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""
        is_indian = jurisdiction.startswith("IN")

        peers_out: list[dict[str, Any]] = []

        if is_indian:
            from ingestion.india.screener import fetch_peers as _fetch_peers

            peers = await _fetch_peers(entity_id)
            for p in peers[:k]:
                peers_out.append({
                    "ticker": p.ticker,
                    "name": p.name,
                    "market_cap": p.market_cap,
                    "pe": p.pe,
                    "roce": p.roce,
                    "sales_growth_5yr": p.sales_growth_5yr,
                })
        else:
            from ingestion.us.yahoo_finance import fetch_peers as _fetch_yahoo_peers

            peers = await _fetch_yahoo_peers(entity_id)
            for p in peers[:k]:
                peers_out.append({
                    "ticker": p.ticker,
                    "name": p.name,
                    "market_cap": p.market_cap,
                    "pe": p.pe,
                    "recommendation": p.recommendation,
                })

        result = {"entity_id": entity_id, "peers": peers_out, "total_count": len(peers_out)}
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("fetch_peers", args, {}, start, error)
