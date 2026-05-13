"""MCP tool: fetch_management_commentary — earnings call transcripts and AR commentary."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "fetch_management_commentary",
    "Fetch earnings call transcripts and management commentary from annual reports. "
    "This is the qualitative signal — how management is positioning the business. Use "
    "this when assessing forward-looking statements, strategy shifts, or tone changes "
    "across quarters. Returns per-quarter commentary with availability status.",
    {"entity_id": str, "quarters": int},
)
async def fetch_management_commentary(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch management commentary / earnings call transcripts."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    quarters = args.get("quarters", 4)
    error: str | None = None

    try:
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""
        is_indian = jurisdiction.startswith("IN")

        commentaries: list[dict[str, Any]] = []

        if is_indian:
            from ingestion.lookup import lookup_company

            entity = await lookup_company(entity_id.split(":", 1)[-1])
            bse_code = entity.bse_code if entity else ""

            from ingestion.india.concalls import fetch_concalls

            transcripts = await fetch_concalls(
                entity_id, num_quarters=quarters, bse_code=bse_code,
            )

            for t in transcripts:
                entry: dict[str, Any] = {
                    "quarter": t.quarter,
                    "date": t.date,
                    "source": t.source_url or "BSE/ResearchBytes",
                    "available": t.available,
                }
                if t.available and t.extracted_text:
                    # Provide a truncated preview; full text accessible via search_corpus
                    preview = t.extracted_text[:2000]
                    entry["text_preview"] = preview
                    entry["full_text_length"] = len(t.extracted_text)
                commentaries.append(entry)
        else:
            from ingestion.us.transcripts import fetch_transcripts

            transcripts = await fetch_transcripts(entity_id, num_quarters=quarters)
            for t in transcripts:
                entry = {
                    "quarter": t.quarter,
                    "date": t.date,
                    "source": t.source,
                    "available": bool(t.full_text),
                }
                if t.full_text:
                    entry["text_preview"] = t.full_text[:2000]
                    entry["full_text_length"] = len(t.full_text)
                commentaries.append(entry)

        result = {
            "entity_id": entity_id,
            "commentaries": commentaries,
            "total_count": len(commentaries),
        }
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("fetch_management_commentary", args, {}, start, error)
