"""Evals route — read-only access to evaluation reports.

GET /evals/latest  — most recent evaluation report
GET /evals/history — historical report summaries
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.models import EvalHistoryResponse, EvalReportSummary

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evals", tags=["evals"])

# Module-level path — patchable in tests
_REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "evals" / "reports"


@router.get("/latest")
async def get_latest_report() -> dict[str, Any]:
    """Return the most recent evaluation report."""
    latest = _REPORTS_DIR / "latest.json"
    if not latest.exists():
        raise HTTPException(status_code=404, detail="No evaluation report found")
    return json.loads(latest.read_text())


@router.get("/history", response_model=EvalHistoryResponse)
async def get_eval_history(limit: int = 10) -> EvalHistoryResponse:
    """Return headline summaries from historical evaluation runs."""
    history_dir = _REPORTS_DIR / "history"
    if not history_dir.is_dir():
        return EvalHistoryResponse(reports=[])

    files = sorted(history_dir.glob("*.json"), reverse=True)[:limit]
    reports: list[EvalReportSummary] = []
    for f in files:
        try:
            data = json.loads(f.read_text())
            reports.append(EvalReportSummary(
                run_id=data.get("run_id", ""),
                run_timestamp=data.get("run_timestamp", ""),
                total=data.get("total", 0),
                passed=data.get("passed", 0),
                failed=data.get("failed", 0),
                pass_rate=data.get("pass_rate", 0.0),
                avg_latency_s=data.get("avg_latency_s", 0.0),
                total_cost_usd=data.get("total_cost_usd", 0.0),
                regression_critical_failures=data.get("regression_critical_failures", []),
            ))
        except Exception:
            logger.warning("Failed to parse eval report: %s", f, exc_info=True)

    return EvalHistoryResponse(reports=reports)
