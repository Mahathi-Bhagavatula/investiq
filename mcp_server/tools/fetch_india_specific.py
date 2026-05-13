"""MCP tool: fetch_india_specific — Indian-market-specific signals."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "fetch_india_specific",
    "Indian-market-specific signals: promoter holding trends, pledging changes, "
    "FII/DII flows, and quarterly shareholding patterns. Returns 'not_applicable' "
    "for non-Indian companies. Essential for assessing promoter commitment and "
    "institutional sentiment in Indian equities.",
    {"entity_id": str},
)
async def fetch_india_specific(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch India-specific shareholding and promoter data."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    error: str | None = None

    try:
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""

        if not jurisdiction.startswith("IN"):
            result = {
                "entity_id": entity_id,
                "applicable": False,
                "message": "India-specific data not applicable for non-Indian companies.",
            }
            return _text_result(result)

        from ingestion.india.screener import fetch_shareholding_pattern

        pattern = await fetch_shareholding_pattern(entity_id)

        quarters_data: list[dict[str, Any]] = []
        for q in pattern.quarters:
            quarters_data.append({
                "quarter": q.quarter,
                "promoter_pct": q.promoter_pct,
                "fii_pct": q.fii_pct,
                "dii_pct": q.dii_pct,
                "public_pct": q.public_pct,
            })

        # Compute trends if we have at least 2 quarters
        trends: dict[str, Any] = {}
        if len(pattern.quarters) >= 2:
            latest = pattern.quarters[0]
            oldest = pattern.quarters[-1]
            for label, attr in [
                ("promoter", "promoter_pct"),
                ("fii", "fii_pct"),
                ("dii", "dii_pct"),
                ("public", "public_pct"),
            ]:
                old_val = getattr(oldest, attr)
                new_val = getattr(latest, attr)
                if old_val is not None and new_val is not None:
                    diff = new_val - old_val
                    if abs(diff) < 0.1:
                        direction = "stable"
                    elif diff > 0:
                        direction = "increasing"
                    else:
                        direction = "decreasing"
                    trends[f"{label}_trend"] = {
                        "direction": direction,
                        "change_pp": round(diff, 2),
                        "latest": new_val,
                        "oldest": old_val,
                        "num_quarters": len(pattern.quarters),
                    }

        # Also fetch fundamentals for promoter pledging data
        from ingestion.india.screener import fetch_fundamentals

        fund = await fetch_fundamentals(entity_id)

        result = {
            "entity_id": entity_id,
            "applicable": True,
            "shareholding_quarterly": quarters_data,
            "trends": trends,
            "promoter_holding_pct": fund.promoter_holding_pct,
            "promoter_pledged_pct": fund.promoter_pledged_pct,
        }
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("fetch_india_specific", args, {}, start, error)
