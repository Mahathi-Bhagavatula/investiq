"""MCP tool: fetch_filings — recent regulatory filings for a company."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


@tool(
    "fetch_filings",
    "Fetch recent regulatory filings for a company. For Indian companies: annual reports, "
    "quarterly results, and corporate announcements from BSE/NSE. For US companies: 10-K, "
    "10-Q, and 8-K filings from SEC EDGAR. Returns a list of filings with dates, headlines, "
    "and source URLs.",
    {"entity_id": str, "num_quarters": int},
)
async def fetch_filings(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch regulatory filings for a company."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    num_quarters = args.get("num_quarters", 4)
    error: str | None = None

    try:
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""
        is_indian = jurisdiction.startswith("IN")

        filings_out: list[dict[str, Any]] = []

        if is_indian:
            # Resolve BSE code for Indian companies
            from ingestion.lookup import lookup_company

            entity = await lookup_company(entity_id.split(":", 1)[-1])
            bse_code = entity.bse_code if entity else ""

            # Fetch announcements (includes AR, quarterly results, board meetings)
            from ingestion.india.nse_bse import fetch_recent_announcements

            announcements = await fetch_recent_announcements(
                entity_id, days=365, bse_code=bse_code,
            )
            for ann in announcements[:num_quarters * 5]:
                filings_out.append({
                    "form_type": ann.category,
                    "date": ann.date,
                    "headline": ann.headline,
                    "summary_500_chars": ann.headline[:500],
                    "url": ann.pdf_url,
                    "source": ann.source,
                })
        else:
            from ingestion.us.sec_edgar import fetch_filings as _fetch_sec

            sec_filings = await _fetch_sec(
                entity_id, form_types=["10-K", "10-Q", "8-K"], num_filings=num_quarters,
            )
            for f in sec_filings:
                filings_out.append({
                    "form_type": f.form_type,
                    "date": f.filing_date,
                    "headline": f"{f.form_type} filing — {f.ticker}",
                    "summary_500_chars": f"SEC {f.form_type} filing for {f.ticker}, accession {f.accession_number}",
                    "url": f.primary_doc_url,
                    "local_path": f.local_path,
                })

        result = {"filings": filings_out, "total_count": len(filings_out)}
        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("fetch_filings", args, {}, start, error)
