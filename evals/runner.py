"""Eval runner — executes the research brief pipeline against golden set inputs.

Runs each golden set entry through the full pipeline via InvestIQOrchestrator,
captures outputs and tool traces, passes them to the LLM judge for scoring,
and aggregates results into an EvalReport.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from agent.runtime import (
    ErrorEvent,
    InvestIQOrchestrator,
    ResultEvent,
    TextEvent,
    ToolResultEvent,
    ToolUseEvent,
)
from evals.llm_judge import judge_response
from evals.models import (
    CategoryStats,
    DifficultyStats,
    EvalReport,
    GoldenSetEntry,
    JudgeVerdict,
    QuestionResult,
    ToolTraceEntry,
)

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_GOLDEN_SET = _PROJECT_ROOT / "evals" / "golden_set.jsonl"
_REPORTS_DIR = _PROJECT_ROOT / "evals" / "reports"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def run_evals(
    golden_set_path: Path = _DEFAULT_GOLDEN_SET,
    output_dir: Path = _REPORTS_DIR,
    only_regression_critical: bool = False,
    parallel: int = 2,
) -> EvalReport:
    """Run the full evaluation harness.

    Loads the golden set, runs each question through the InvestIQOrchestrator,
    judges answers with the LLM judge, and returns an aggregated EvalReport.
    """
    load_dotenv()

    entries = _load_golden_set(golden_set_path, only_critical=only_regression_critical)
    if not entries:
        msg = f"No golden set entries found in {golden_set_path}"
        raise ValueError(msg)

    print(f"\n  Running {len(entries)} eval questions (parallel={parallel})...\n")

    orch = InvestIQOrchestrator()
    semaphore = asyncio.Semaphore(parallel)

    tasks = [
        _run_single_question(orch, entry, semaphore, idx, len(entries))
        for idx, entry in enumerate(entries, 1)
    ]
    results = await asyncio.gather(*tasks)

    report = _aggregate_results(list(results), golden_set_path)
    latest_path, history_path = _save_report(report, output_dir)

    print(f"\n  Report saved: {latest_path}")
    print(f"  History copy: {history_path}")
    _print_summary(report)

    return report


# ---------------------------------------------------------------------------
# Single question execution
# ---------------------------------------------------------------------------


async def _run_single_question(
    orch: InvestIQOrchestrator,
    entry: GoldenSetEntry,
    semaphore: asyncio.Semaphore,
    idx: int,
    total: int,
) -> QuestionResult:
    """Run a single golden set question and return the result."""
    async with semaphore:
        print(f"  [{idx}/{total}] {entry.id}: {entry.question[:60]}...")

        start = time.monotonic()
        text_parts: list[str] = []
        tool_trace: list[ToolTraceEntry] = []
        pending_tool_uses: dict[str, ToolUseEvent] = {}
        cost_usd = 0.0
        conversation_id = ""
        error_msg: str | None = None

        try:
            conversation_id = await orch.start_conversation(entity_id=entry.entity_id)

            async for event in orch.send_user_message(
                conversation_id, entry.question, with_opinion=False
            ):
                if isinstance(event, TextEvent):
                    text_parts.append(event.text)

                elif isinstance(event, ToolUseEvent):
                    pending_tool_uses[event.tool_use_id] = event

                elif isinstance(event, ToolResultEvent):
                    # Pair with the corresponding ToolUseEvent
                    tool_use = pending_tool_uses.pop(event.tool_use_id, None)
                    tool_trace.append(ToolTraceEntry(
                        tool_name=tool_use.tool_name if tool_use else "unknown",
                        tool_input=tool_use.tool_input if tool_use else {},
                        tool_use_id=event.tool_use_id,
                        result_content=event.content,
                        is_error=event.is_error,
                    ))

                elif isinstance(event, ResultEvent):
                    cost_usd = event.cost_usd
                    conversation_id = event.session_id or conversation_id

                elif isinstance(event, ErrorEvent):
                    error_msg = event.message

        except Exception as exc:
            logger.error("Question %s failed: %s", entry.id, exc, exc_info=True)
            error_msg = str(exc)

        elapsed = time.monotonic() - start
        final_answer = "".join(text_parts)

        # Judge the response (skip if system error with no answer)
        verdict: JudgeVerdict | None = None
        if final_answer and not error_msg:
            try:
                verdict = await judge_response(entry, final_answer, tool_trace)
            except Exception as exc:
                logger.error("Judge failed for %s: %s", entry.id, exc)
                verdict = JudgeVerdict(
                    score=0,
                    passed=False,
                    reasoning=f"Judge error: {exc}",
                    violations=["judge_system_error"],
                )

        status = "PASS" if (verdict and verdict.passed) else "FAIL"
        score = verdict.score if verdict else 0
        print(f"  [{idx}/{total}] {entry.id}: {status} (score={score}, {elapsed:.1f}s)")

        return QuestionResult(
            question_id=entry.id,
            entity_id=entry.entity_id,
            question=entry.question,
            category=entry.category,
            difficulty=entry.difficulty,
            regression_critical=entry.regression_critical,
            final_answer=final_answer,
            tool_trace=tool_trace,
            latency_s=round(elapsed, 2),
            cost_usd=round(cost_usd, 6),
            judge_verdict=verdict,
            conversation_id=conversation_id,
            error=error_msg,
        )


# ---------------------------------------------------------------------------
# Golden set loading
# ---------------------------------------------------------------------------


def _load_golden_set(
    path: Path,
    only_critical: bool = False,
) -> list[GoldenSetEntry]:
    """Load golden set entries from a JSONL file.

    If only_critical is True, filters to regression_critical entries only.
    """
    entries: list[GoldenSetEntry] = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                entry = GoldenSetEntry(**data)
                if only_critical and not entry.regression_critical:
                    continue
                entries.append(entry)
            except (json.JSONDecodeError, ValueError) as exc:
                logger.warning("Skipping line %d in %s: %s", line_num, path, exc)

    return entries


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _aggregate_results(
    results: list[QuestionResult],
    golden_set_path: Path,
) -> EvalReport:
    """Aggregate per-question results into an EvalReport."""
    run_id = str(uuid4())[:8]
    now = datetime.now(timezone.utc).isoformat()

    total = len(results)
    passed = sum(1 for r in results if r.judge_verdict and r.judge_verdict.passed)
    failed = total - passed

    # Regression critical failures
    regression_failures = [
        r.question_id
        for r in results
        if r.regression_critical and (not r.judge_verdict or not r.judge_verdict.passed)
    ]

    # By category
    by_cat: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    category_stats = [
        _compute_group_stats(cat, items, "category")
        for cat, items in sorted(by_cat.items())
    ]

    # By difficulty
    by_diff: dict[str, list[QuestionResult]] = defaultdict(list)
    for r in results:
        by_diff[r.difficulty].append(r)

    difficulty_stats = [
        _compute_group_stats(diff, items, "difficulty")
        for diff, items in sorted(by_diff.items())
    ]

    avg_latency = sum(r.latency_s for r in results) / total if total else 0.0
    total_cost = sum(r.cost_usd for r in results)

    return EvalReport(
        run_id=run_id,
        run_timestamp=now,
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=round(passed / total, 4) if total else 0.0,
        by_category=category_stats,
        by_difficulty=difficulty_stats,
        avg_latency_s=round(avg_latency, 2),
        total_cost_usd=round(total_cost, 4),
        per_question_results=results,
        regression_critical_failures=regression_failures,
    )


def _compute_group_stats(
    name: str,
    items: list[QuestionResult],
    stat_type: str,
) -> CategoryStats | DifficultyStats:
    """Compute pass/fail stats for a group of results."""
    total = len(items)
    passed = sum(1 for r in items if r.judge_verdict and r.judge_verdict.passed)
    failed = total - passed
    scores = [r.judge_verdict.score for r in items if r.judge_verdict]
    avg_score = sum(scores) / len(scores) if scores else 0.0

    kwargs = {
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "avg_score": round(avg_score, 2),
    }

    if stat_type == "difficulty":
        return DifficultyStats(difficulty=name, **kwargs)
    return CategoryStats(category=name, **kwargs)


# ---------------------------------------------------------------------------
# Report saving
# ---------------------------------------------------------------------------


def _save_report(report: EvalReport, output_dir: Path) -> tuple[Path, Path]:
    """Save the report as latest.json and a timestamped history copy.

    Returns (latest_path, history_path).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    history_dir = output_dir / "history"
    history_dir.mkdir(parents=True, exist_ok=True)

    report_json = report.model_dump_json(indent=2)

    latest_path = output_dir / "latest.json"
    latest_path.write_text(report_json)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    history_path = history_dir / f"{timestamp}.json"
    history_path.write_text(report_json)

    return latest_path, history_path


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------


def _print_summary(report: EvalReport) -> None:
    """Print a concise summary to the console."""
    print(f"\n  {'=' * 50}")
    print(f"  Eval Run: {report.run_id}")
    print(f"  Pass Rate: {report.passed}/{report.total} ({report.pass_rate:.0%})")
    print(f"  Avg Latency: {report.avg_latency_s:.1f}s")
    print(f"  Total Cost: ${report.total_cost_usd:.4f}")

    if report.regression_critical_failures:
        print(f"\n  REGRESSION FAILURES ({len(report.regression_critical_failures)}):")
        for qid in report.regression_critical_failures:
            print(f"    - {qid}")

    print(f"\n  By Category:")
    for cat in report.by_category:
        print(f"    {cat.category:20s} {cat.passed}/{cat.total} (avg {cat.avg_score:.1f})")

    print(f"\n  By Difficulty:")
    for diff in report.by_difficulty:
        print(f"    {diff.difficulty:10s} {diff.passed}/{diff.total} (avg {diff.avg_score:.1f})")

    print(f"  {'=' * 50}\n")
