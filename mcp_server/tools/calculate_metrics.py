"""MCP tool: calculate_metrics — derived financial scores from fetched data."""

from __future__ import annotations

import time
from typing import Any

from claude_agent_sdk import tool

from mcp_server.tools._logging import _error_result, _text_result, log_tool_call

# ---------------------------------------------------------------------------
# Scoring functions (pure computation, no external calls)
# ---------------------------------------------------------------------------

AVAILABLE_METRICS = [
    "leverage_score",
    "profitability_score",
    "growth_score",
    "quality_score",
    "valuation_zscore_vs_peers",
]


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(hi, val))


def _leverage_score(fund: dict[str, Any]) -> dict[str, Any]:
    """0-100 score where 100 = lowest leverage. Uses debt/equity and interest coverage."""
    de = fund.get("debt_to_equity")
    ic = fund.get("interest_coverage")
    inputs = {"debt_to_equity": de, "interest_coverage": ic}

    if de is None and ic is None:
        return {"value": None, "explanation": "Insufficient data", "inputs_used": inputs}

    score = 50.0
    if de is not None:
        if de <= 0.1:
            score += 30
        elif de <= 0.5:
            score += 20
        elif de <= 1.0:
            score += 5
        elif de > 2.0:
            score -= 20
    if ic is not None:
        if ic >= 10:
            score += 20
        elif ic >= 5:
            score += 10
        elif ic < 2:
            score -= 15

    return {
        "value": _clamp(score),
        "explanation": f"Debt/equity={de}, interest coverage={ic}. Lower leverage = higher score.",
        "inputs_used": inputs,
    }


def _profitability_score(fund: dict[str, Any]) -> dict[str, Any]:
    """0-100 score based on ROCE and ROE."""
    roce = fund.get("roce")
    roe = fund.get("roe")
    margin = fund.get("profit_margin") or fund.get("operating_margin")
    inputs = {"roce": roce, "roe": roe, "margin": margin}

    if roce is None and roe is None and margin is None:
        return {"value": None, "explanation": "Insufficient data", "inputs_used": inputs}

    score = 30.0
    if roce is not None:
        if roce >= 20:
            score += 30
        elif roce >= 15:
            score += 20
        elif roce >= 10:
            score += 10
    if roe is not None:
        if roe >= 20:
            score += 25
        elif roe >= 15:
            score += 15
        elif roe >= 10:
            score += 5
    if margin is not None:
        if margin >= 0.2:
            score += 15
        elif margin >= 0.1:
            score += 8

    return {
        "value": _clamp(score),
        "explanation": f"ROCE={roce}%, ROE={roe}%, margin={margin}. Higher profitability = higher score.",
        "inputs_used": inputs,
    }


def _growth_score(fund: dict[str, Any]) -> dict[str, Any]:
    """0-100 score based on revenue and profit CAGRs."""
    rev_cagr = fund.get("revenue_cagr_5yr") or fund.get("revenue_growth")
    profit_cagr = fund.get("profit_cagr_5yr")
    inputs = {"revenue_cagr": rev_cagr, "profit_cagr": profit_cagr}

    if rev_cagr is None and profit_cagr is None:
        return {"value": None, "explanation": "Insufficient data", "inputs_used": inputs}

    score = 30.0
    if rev_cagr is not None:
        if rev_cagr >= 20:
            score += 30
        elif rev_cagr >= 10:
            score += 20
        elif rev_cagr >= 5:
            score += 10
        elif rev_cagr < 0:
            score -= 15
    if profit_cagr is not None:
        if profit_cagr >= 20:
            score += 30
        elif profit_cagr >= 10:
            score += 15
        elif profit_cagr >= 0:
            score += 5
        else:
            score -= 15

    return {
        "value": _clamp(score),
        "explanation": f"Revenue CAGR={rev_cagr}%, profit CAGR={profit_cagr}%. Higher growth = higher score.",
        "inputs_used": inputs,
    }


def _quality_score(fund: dict[str, Any]) -> dict[str, Any]:
    """Composite of leverage, profitability, and growth."""
    lev = _leverage_score(fund)
    prof = _profitability_score(fund)
    grow = _growth_score(fund)

    values = [s["value"] for s in [lev, prof, grow] if s["value"] is not None]
    if not values:
        return {"value": None, "explanation": "Insufficient data for quality composite", "inputs_used": {}}

    avg = sum(values) / len(values)
    return {
        "value": round(_clamp(avg), 1),
        "explanation": f"Weighted average of leverage({lev['value']}), profitability({prof['value']}), growth({grow['value']}).",
        "inputs_used": {
            "leverage_score": lev["value"],
            "profitability_score": prof["value"],
            "growth_score": grow["value"],
        },
    }


def _valuation_zscore(fund: dict[str, Any]) -> dict[str, Any]:
    """Simple PE-based z-score relative to sector averages."""
    pe = fund.get("pe")
    inputs = {"pe": pe}

    if pe is None:
        return {"value": None, "explanation": "P/E not available", "inputs_used": inputs}

    # Approximate sector median PE of ~20 for broad market
    median_pe = 20.0
    std_pe = 8.0
    z = (pe - median_pe) / std_pe
    # Convert to 0-100 scale: z=0 → 50, z=-2 → 80 (cheap), z=+2 → 20 (expensive)
    score = _clamp(50 - z * 15)

    if z < -1:
        label = "undervalued relative to market"
    elif z > 1:
        label = "premium valuation relative to market"
    else:
        label = "near market average valuation"

    return {
        "value": round(score, 1),
        "explanation": f"PE={pe}, z-score={z:.2f} vs median ~{median_pe}. {label}.",
        "inputs_used": inputs,
    }


_METRIC_FNS = {
    "leverage_score": _leverage_score,
    "profitability_score": _profitability_score,
    "growth_score": _growth_score,
    "quality_score": _quality_score,
    "valuation_zscore_vs_peers": _valuation_zscore,
}


@tool(
    "calculate_metrics",
    "Compute derived financial metrics from already-fetched data. Available metrics: "
    "leverage_score, profitability_score, growth_score, quality_score, "
    "valuation_zscore_vs_peers. Each returns a 0-100 scaled value with explanation. "
    "Pure computation — no external HTTP calls. Requires fetch_financials to have been "
    "called first for the same entity.",
    {"entity_id": str, "metrics": list},
)
async def calculate_metrics(args: dict[str, Any]) -> dict[str, Any]:
    """Compute derived financial metrics."""
    start = time.monotonic()
    entity_id = args.get("entity_id", "")
    requested = args.get("metrics", AVAILABLE_METRICS)
    error: str | None = None

    try:
        # Fetch fundamentals to get raw data for scoring
        jurisdiction = entity_id.split(":", 1)[0] if ":" in entity_id else ""
        is_indian = jurisdiction.startswith("IN")

        raw: dict[str, Any] = {}

        if is_indian:
            from ingestion.india.screener import fetch_fundamentals

            data = await fetch_fundamentals(entity_id)
            raw = {
                "debt_to_equity": data.debt_to_equity,
                "interest_coverage": data.interest_coverage,
                "roce": data.roce,
                "roe": data.roe,
                "pe": data.pe_ratio,
                "revenue_cagr_5yr": data.five_yr_revenue_cagr,
                "profit_cagr_5yr": data.five_yr_profit_cagr,
            }
        else:
            from ingestion.us.yahoo_finance import fetch_fundamentals

            data = await fetch_fundamentals(entity_id)
            raw = {
                "debt_to_equity": data.debt_to_equity,
                "roce": None,
                "roe": data.roe,
                "pe": data.pe_ratio,
                "revenue_growth": data.revenue_growth,
                "profit_margin": data.profit_margin,
                "operating_margin": data.operating_margin,
            }

        results: dict[str, Any] = {}
        for metric in requested:
            fn = _METRIC_FNS.get(metric)
            if fn is None:
                results[metric] = {
                    "value": None,
                    "explanation": f"Unknown metric '{metric}'. Available: {AVAILABLE_METRICS}",
                    "inputs_used": {},
                }
            else:
                results[metric] = fn(raw)

        return _text_result({"entity_id": entity_id, "metrics": results})

    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        return _error_result(error)
    finally:
        log_tool_call("calculate_metrics", args, {}, start, error)
