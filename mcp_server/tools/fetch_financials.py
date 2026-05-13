"""MCP tool: fetch_financials — structured financial fundamentals."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call


def _resolve_jurisdiction(entity_id: str) -> str:
    """Extract jurisdiction from entity_id format 'JURISDICTION:TICKER'."""
    if ":" in entity_id:
        return entity_id.split(":", 1)[0]
    return ""


@tool(
    "fetch_financials",
    "Fetch structured financial fundamentals: market cap, P/E, ROCE, debt ratios, "
    "multi-year growth rates. For Indian companies includes promoter holding and pledging. "
    "Returns normalized data with jurisdiction-specific extras.",
    {"entity_id": str},
)
async def fetch_financials(args: dict[str, Any]) -> dict[str, Any]:
    """Fetch financial fundamentals for a company."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    error: str | None = None

    try:
        jurisdiction = _resolve_jurisdiction(entity_id)
        is_indian = jurisdiction.startswith("IN")
        now = datetime.now(UTC).isoformat()

        if is_indian:
            from ingestion.india.screener import fetch_fundamentals

            data = await fetch_fundamentals(entity_id)
            result = {
                "entity_id": entity_id,
                "currency": "INR",
                "as_of": data.last_updated or now,
                "core": {
                    "name": data.name,
                    "ticker": data.ticker,
                    "market_cap": data.market_cap_cr,
                    "market_cap_unit": "Cr INR",
                    "current_price": data.current_price,
                    "pe": data.pe_ratio,
                    "pb": None,
                    "book_value": data.book_value,
                    "roce": data.roce,
                    "roe": data.roe,
                    "debt_to_equity": data.debt_to_equity,
                    "interest_coverage": data.interest_coverage,
                    "dividend_yield": data.dividend_yield,
                },
                "growth": {
                    "revenue_cagr_5yr": data.five_yr_revenue_cagr,
                    "profit_cagr_5yr": data.five_yr_profit_cagr,
                    "stock_cagr_5yr": data.five_yr_stock_cagr,
                },
                "extras": {
                    "promoter_holding_pct": data.promoter_holding_pct,
                    "promoter_pledged_pct": data.promoter_pledged_pct,
                    "sales_5yr": [
                        {"year": yv.year, "value": yv.value} for yv in data.sales_5yr
                    ],
                    "profit_5yr": [
                        {"year": yv.year, "value": yv.value} for yv in data.profit_5yr
                    ],
                },
            }
        else:
            from ingestion.us.yahoo_finance import fetch_fundamentals

            data = await fetch_fundamentals(entity_id)
            result = {
                "entity_id": entity_id,
                "currency": "USD",
                "as_of": data.last_updated or now,
                "core": {
                    "name": data.name,
                    "ticker": data.ticker,
                    "market_cap": data.market_cap,
                    "market_cap_unit": "USD",
                    "current_price": data.current_price,
                    "pe": data.pe_ratio,
                    "forward_pe": data.forward_pe,
                    "pb": data.price_to_book,
                    "peg_ratio": data.peg_ratio,
                    "roce": None,
                    "roe": data.roe,
                    "debt_to_equity": data.debt_to_equity,
                    "dividend_yield": data.dividend_yield,
                },
                "growth": {
                    "revenue": data.revenue,
                    "revenue_growth": data.revenue_growth,
                    "profit_margin": data.profit_margin,
                    "operating_margin": data.operating_margin,
                    "eps_trailing": data.eps_trailing,
                    "eps_forward": data.eps_forward,
                },
                "extras": {
                    "free_cash_flow": data.free_cash_flow,
                    "beta": data.beta,
                    "fifty_two_week_high": data.fifty_two_week_high,
                    "fifty_two_week_low": data.fifty_two_week_low,
                    "sector": data.sector,
                    "industry": data.industry,
                },
            }

        return _text_result(result)

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("fetch_financials", args, {}, start, error)
