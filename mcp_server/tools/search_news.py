"""MCP tool: search_news — recent news articles about a company."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "search_news",
    "Search recent news articles about a company. Returns titles, summaries, dates, and "
    "URLs. Useful for assessing current market sentiment and recent material developments. "
    "For Indian companies uses MoneyControl; for US companies returns empty (news not yet "
    "integrated for US market).",
    {"entity_id": str, "recency_days": int},
)
async def search_news(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch recent news for a company."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    recency_days = args.get("recency_days", 30)
    error: str | None = None

    try:
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""
        is_indian = jurisdiction.startswith("IN")

        articles_out: list[dict[str, Any]] = []

        if is_indian:
            from ingestion.india.moneycontrol import fetch_recent_news

            items = await fetch_recent_news(entity_id, days=recency_days)
            for item in items:
                articles_out.append({
                    "title": item.title,
                    "summary": item.summary,
                    "date": item.date,
                    "url": item.url,
                    "source": item.source,
                })
        else:
            # US news sources not yet integrated — return empty gracefully
            articles_out = []

        result = {
            "entity_id": entity_id,
            "articles": articles_out,
            "total_count": len(articles_out),
            "recency_days": recency_days,
        }
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("search_news", args, {}, start, error)
