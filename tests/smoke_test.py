"""End-to-end smoke tests for InvestIQ.

Runs 7 scenarios through the full agent pipeline and writes results
to tests/smoke_results.md.

Prerequisites:
  - ANTHROPIC_API_KEY set in environment or .env
  - VOYAGE_API_KEY set (only needed if data not pre-ingested)
  - Internet access for live data fetches

Usage:
  .venv/bin/python tests/smoke_test.py
  .venv/bin/python tests/smoke_test.py --scenario 1     # Run one scenario
  .venv/bin/python tests/smoke_test.py --skip-ingest     # Skip pre-ingestion
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from agent.runtime import (
    ConversationEvent,
    ErrorEvent,
    InvestIQOrchestrator,
    ResultEvent,
    SubagentEvent,
    TextEvent,
    ToolResultEvent,
    ToolUseEvent,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("smoke_test")

TRACE_FILE = PROJECT_ROOT / "data" / "logs" / "agent_trace.jsonl"
RESULTS_FILE = PROJECT_ROOT / "tests" / "smoke_results.md"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ScenarioResult:
    scenario_id: int
    title: str
    query: str
    session_type: str  # "new" | "followup"
    conversation_id: str = ""
    latency_s: float = 0.0
    total_tool_calls: int = 0
    total_cost_usd: float = 0.0
    tool_names_used: list[str] = field(default_factory=list)
    subagents_started: list[str] = field(default_factory=list)
    subagents_completed: list[str] = field(default_factory=list)
    brief_text: str = ""
    error_events: list[str] = field(default_factory=list)
    stop_reason: str | None = None
    passed: bool = False
    quality_score: int = 0  # 1-5 subjective
    discrepancies: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------


async def run_scenario(
    orch: InvestIQOrchestrator,
    scenario_id: int,
    title: str,
    query: str,
    conversation_id: str | None = None,
    with_opinion: bool = False,
) -> ScenarioResult:
    """Run a single scenario and collect results."""
    is_new = conversation_id is None
    result = ScenarioResult(
        scenario_id=scenario_id,
        title=title,
        query=query,
        session_type="new" if is_new else "followup",
    )

    # Start new conversation if needed
    if is_new:
        conversation_id = await orch.start_conversation()
    result.conversation_id = conversation_id

    print(f"\n{'='*60}")
    print(f"Scenario {scenario_id}: {title}")
    print(f"Query: {query[:80]}...")
    print(f"Session: {'new' if is_new else 'followup'} ({conversation_id[:12]}...)")
    print(f"{'='*60}")

    start = time.monotonic()
    text_parts: list[str] = []

    try:
        async for event in orch.send_user_message(
            conversation_id, query, with_opinion=with_opinion,
        ):
            if isinstance(event, TextEvent):
                text_parts.append(event.text)
                # Print streamed text
                print(event.text, end="", flush=True)

            elif isinstance(event, ToolUseEvent):
                result.total_tool_calls += 1
                result.tool_names_used.append(event.tool_name)
                print(f"\n  [TOOL] {event.tool_name}", flush=True)

            elif isinstance(event, ToolResultEvent):
                status = "ERROR" if event.is_error else "OK"
                preview = event.content[:60].replace("\n", " ")
                print(f"  [RESULT:{status}] {preview}...", flush=True)

            elif isinstance(event, SubagentEvent):
                if event.status == "started":
                    result.subagents_started.append(event.agent_name)
                    print(f"\n  [AGENT] {event.agent_name} started", flush=True)
                elif event.status in ("completed", "failed"):
                    result.subagents_completed.append(f"{event.agent_name}:{event.status}")
                    print(f"  [AGENT] {event.agent_name} {event.status}", flush=True)

            elif isinstance(event, ResultEvent):
                result.total_cost_usd = event.cost_usd
                result.stop_reason = event.stop_reason
                print(f"\n  [DONE] ${event.cost_usd:.4f} | {event.num_turns} turns | {event.duration_ms}ms", flush=True)

            elif isinstance(event, ErrorEvent):
                result.error_events.append(event.message)
                print(f"\n  [ERROR] {event.message}", flush=True)

    except Exception as exc:
        result.error_events.append(f"Exception: {exc}")
        print(f"\n  [EXCEPTION] {exc}", flush=True)

    result.latency_s = round(time.monotonic() - start, 1)
    result.brief_text = "".join(text_parts)

    # Determine pass/fail
    if result.error_events:
        # Scenario 7 (FAKECOMPANYXYZ) expects an error
        if scenario_id == 7:
            result.passed = not any("crash" in e.lower() or "traceback" in e.lower() for e in result.error_events)
        else:
            result.passed = False
    else:
        result.passed = len(result.brief_text) > 50

    print(f"\n  Latency: {result.latency_s}s")
    print(f"  Tool calls: {result.total_tool_calls}")
    print(f"  Tools: {', '.join(set(result.tool_names_used)) or 'none'}")
    print(f"  Subagents: {', '.join(result.subagents_started) or 'none'}")
    print(f"  Brief length: {len(result.brief_text)} chars")
    print(f"  Result: {'PASS' if result.passed else 'FAIL'}")

    return result


# ---------------------------------------------------------------------------
# Spot-check helpers
# ---------------------------------------------------------------------------


def spot_check_reliance(result: ScenarioResult) -> None:
    """Scenario 1: spot-check Reliance brief against known data."""
    text = result.brief_text.lower()

    checks = [
        ("lookup resolved", "in-nse:reliance" in text or "reliance industries" in text),
        ("has market cap", "market cap" in text or "₹" in text or "cr" in text),
        ("has PE ratio", "p/e" in text or "pe ratio" in text or "pe " in text),
        ("has ROCE", "roce" in text or "return on capital" in text),
        ("has risk section", "risk" in text),
        ("has peer section", "peer" in text or "comparison" in text or "competitor" in text),
    ]

    for label, check in checks:
        if not check:
            result.discrepancies.append(f"Missing: {label}")
        else:
            result.notes.append(f"OK: {label}")


def spot_check_tcs(result: ScenarioResult) -> None:
    """Scenario 4: check TCS-specific content."""
    text = result.brief_text.lower()

    checks = [
        ("mentions TCS", "tcs" in text or "tata consultancy" in text),
        ("IT/tech sector mentioned", "technology" in text or "it services" in text or "software" in text),
        ("rupee risk discussed", "rupee" in text or "currency" in text or "forex" in text or "exchange rate" in text),
    ]

    for label, check in checks:
        if not check:
            result.discrepancies.append(f"Missing: {label}")
        else:
            result.notes.append(f"OK: {label}")


def spot_check_hdfc_opinion(result: ScenarioResult) -> None:
    """Scenario 5: check opinion mode output."""
    text = result.brief_text.lower()

    checks = [
        ("has opinion section", "opinion" in text or "directional" in text or "view" in text),
        ("has caveats", "caveat" in text or "limitation" in text or "risk" in text or "disclaim" in text),
        ("no raw BUY signal", "buy" not in text.split("opinion")[0] if "opinion" in text else True),
    ]

    for label, check in checks:
        if not check:
            result.discrepancies.append(f"Issue: {label}")
        else:
            result.notes.append(f"OK: {label}")


def spot_check_nvda(result: ScenarioResult) -> None:
    """Scenario 6: check US-jurisdiction routing."""
    text = result.brief_text.lower()

    checks = [
        ("mentions NVIDIA", "nvidia" in text or "nvda" in text),
        ("US data sources", "sec" in text or "edgar" in text or "yahoo" in text or "10-k" in text or "filing" in text),
        ("no screener.in references", "screener.in" not in text),
    ]

    for label, check in checks:
        if not check:
            result.discrepancies.append(f"Issue: {label}")
        else:
            result.notes.append(f"OK: {label}")


# ---------------------------------------------------------------------------
# Cost from trace log
# ---------------------------------------------------------------------------


def get_session_cost(session_id: str) -> tuple[float, int]:
    """Read agent_trace.jsonl and sum cost + call count for a session."""
    if not TRACE_FILE.exists():
        return 0.0, 0

    total_cost = 0.0
    call_count = 0

    with open(TRACE_FILE) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("session_id") != session_id:
                continue
            if entry.get("phase") == "pre":
                call_count += 1
            cost = entry.get("cost_committed_usd", 0)
            if cost:
                total_cost += cost

    return total_cost, call_count


# ---------------------------------------------------------------------------
# Markdown report writer
# ---------------------------------------------------------------------------


def write_results(results: list[ScenarioResult], total_time: float) -> None:
    """Write smoke_results.md."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    lines: list[str] = [
        "# InvestIQ Smoke Test Results",
        "",
        f"**Run date:** {now}",
        f"**Total time:** {total_time:.0f}s",
        f"**Scenarios:** {len(results)} ({sum(1 for r in results if r.passed)} passed, "
        f"{sum(1 for r in results if not r.passed)} failed)",
        "",
        "---",
        "",
    ]

    # Summary table
    lines.append("## Summary")
    lines.append("")
    lines.append("| # | Scenario | Status | Latency | Tool Calls | Cost | Quality |")
    lines.append("|---|----------|--------|---------|------------|------|---------|")
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        quality = f"{r.quality_score}/5" if r.quality_score else "N/A"
        lines.append(
            f"| {r.scenario_id} | {r.title[:40]} | {status} | {r.latency_s}s | "
            f"{r.total_tool_calls} | ${r.total_cost_usd:.4f} | {quality} |"
        )
    lines.append("")

    # Per-scenario details
    for r in results:
        lines.append(f"## Scenario {r.scenario_id}: {r.title}")
        lines.append("")
        lines.append(f"- **Query:** `{r.query}`")
        lines.append(f"- **Session:** {r.session_type} (`{r.conversation_id[:16]}...`)")
        lines.append(f"- **Status:** {'PASS' if r.passed else 'FAIL'}")
        lines.append(f"- **Latency:** {r.latency_s}s")
        lines.append(f"- **Tool calls:** {r.total_tool_calls}")
        lines.append(f"- **Tools used:** {', '.join(set(r.tool_names_used)) or 'none'}")
        lines.append(f"- **Subagents started:** {', '.join(r.subagents_started) or 'none'}")
        lines.append(f"- **Subagent results:** {', '.join(r.subagents_completed) or 'none'}")
        lines.append(f"- **Cost:** ${r.total_cost_usd:.4f}")
        lines.append(f"- **Brief length:** {len(r.brief_text)} chars")
        lines.append(f"- **Stop reason:** {r.stop_reason or 'N/A'}")
        lines.append(f"- **Quality:** {r.quality_score}/5" if r.quality_score else "- **Quality:** not scored")
        lines.append("")

        if r.error_events:
            lines.append("### Errors")
            for e in r.error_events:
                lines.append(f"- {e}")
            lines.append("")

        if r.notes:
            lines.append("### Spot-checks")
            for n in r.notes:
                lines.append(f"- {n}")
            lines.append("")

        if r.discrepancies:
            lines.append("### Discrepancies")
            for d in r.discrepancies:
                lines.append(f"- {d}")
            lines.append("")

        if r.issues:
            lines.append("### Issues")
            for issue in r.issues:
                lines.append(f"- {issue}")
            lines.append("")

        # Brief preview (first 500 chars)
        if r.brief_text:
            preview = r.brief_text[:500].replace("\n", "\n> ")
            lines.append("### Brief Preview")
            lines.append("")
            lines.append(f"> {preview}")
            if len(r.brief_text) > 500:
                lines.append(f"> ... ({len(r.brief_text) - 500} more chars)")
            lines.append("")

        lines.append("---")
        lines.append("")

    # Issues summary
    all_issues: list[str] = []
    for r in results:
        for issue in r.issues:
            all_issues.append(f"S{r.scenario_id}: {issue}")
        for d in r.discrepancies:
            all_issues.append(f"S{r.scenario_id}: {d}")

    if all_issues:
        lines.append("## Issues Summary")
        lines.append("")
        lines.append("### P0 (wrong data or crashes)")
        lines.append("")
        p0 = [i for i in all_issues if "crash" in i.lower() or "wrong" in i.lower() or "error" in i.lower()]
        if p0:
            for i in p0:
                lines.append(f"- {i}")
        else:
            lines.append("- None found")
        lines.append("")

        lines.append("### P1 (missing sections, formatting)")
        lines.append("")
        p1 = [i for i in all_issues if i not in p0]
        if p1:
            for i in p1:
                lines.append(f"- {i}")
        else:
            lines.append("- None found")
        lines.append("")

    RESULTS_FILE.write_text("\n".join(lines))
    print(f"\nResults written to {RESULTS_FILE}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def run_all(scenarios: list[int] | None = None) -> None:
    """Run all 7 scenarios (or a subset)."""
    # Load .env if present
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY not set.")
        print("Set it in .env or export it before running smoke tests.")
        print("  cp .env.example .env  # then fill in your key")
        sys.exit(1)

    orch = InvestIQOrchestrator()
    results: list[ScenarioResult] = []
    total_start = time.monotonic()

    run_scenario_ids = set(scenarios) if scenarios else set(range(1, 8))

    # ---- Scenario 1: Reliance brief ----
    cid_reliance: str | None = None
    if 1 in run_scenario_ids:
        r1 = await run_scenario(
            orch, 1,
            "Reliance Industries Brief",
            "brief on Reliance Industries, 3-5 year horizon, client advisory, client overweight banking",
        )
        cid_reliance = r1.conversation_id
        spot_check_reliance(r1)
        results.append(r1)

    # ---- Scenario 2: Follow-up HDFC comparison ----
    if 2 in run_scenario_ids:
        if cid_reliance is None:
            # Need scenario 1 first
            cid_reliance = await orch.start_conversation()
            # Fake a first turn
            from storage.sqlite_db import SQLiteDB
            async with SQLiteDB() as db:
                await db.update_conversation(cid_reliance, messages=[
                    {"role": "user", "content": "Analyze Reliance"},
                    {"role": "assistant", "content": "Brief stub for testing follow-up."},
                ], brief_context="Brief stub", state_json={"stage": "complete"})

        r2 = await run_scenario(
            orch, 2,
            "Follow-up: HDFC Bank comparison",
            "How does this compare to HDFC Bank on profitability?",
            conversation_id=cid_reliance,
        )
        results.append(r2)

    # ---- Scenario 3: Follow-up horizon change ----
    if 3 in run_scenario_ids:
        if cid_reliance is None:
            print("SKIP: Scenario 3 requires scenario 1 or 2 first")
        else:
            r3 = await run_scenario(
                orch, 3,
                "Follow-up: Horizon change",
                "If I needed to exit in 18 months instead of 3 years, what would change?",
                conversation_id=cid_reliance,
            )
            # Check it acknowledges original horizon
            if "3" in r3.brief_text or "year" in r3.brief_text.lower() or "horizon" in r3.brief_text.lower():
                r3.notes.append("OK: acknowledges original horizon")
            else:
                r3.discrepancies.append("Missing: does not acknowledge original longer horizon")
            results.append(r3)

    # ---- Scenario 4: TCS brief ----
    if 4 in run_scenario_ids:
        r4 = await run_scenario(
            orch, 4,
            "TCS Brief",
            "brief on TCS, 1-3 year horizon, own portfolio, no constraints",
        )
        spot_check_tcs(r4)
        results.append(r4)

    # ---- Scenario 5: HDFCBANK with opinion ----
    if 5 in run_scenario_ids:
        r5 = await run_scenario(
            orch, 5,
            "HDFCBANK with Opinion",
            "brief on HDFCBANK with opinion",
            with_opinion=True,
        )
        spot_check_hdfc_opinion(r5)
        results.append(r5)

    # ---- Scenario 6: NVDA (US fallback) ----
    if 6 in run_scenario_ids:
        r6 = await run_scenario(
            orch, 6,
            "NVDA (US jurisdiction)",
            "brief on NVDA, 3-5yr, own portfolio",
        )
        spot_check_nvda(r6)
        results.append(r6)

    # ---- Scenario 7: Unknown company ----
    if 7 in run_scenario_ids:
        r7 = await run_scenario(
            orch, 7,
            "Unknown company (error handling)",
            "brief on FAKECOMPANYXYZ",
        )
        # Check graceful handling
        if r7.brief_text and ("not found" in r7.brief_text.lower()
                               or "could not" in r7.brief_text.lower()
                               or "unable" in r7.brief_text.lower()
                               or "don't have" in r7.brief_text.lower()
                               or "cannot" in r7.brief_text.lower()):
            r7.notes.append("OK: polite error message")
            r7.passed = True
        elif r7.error_events:
            # Check if it's a graceful error
            if not any("traceback" in e.lower() for e in r7.error_events):
                r7.notes.append("OK: error event without crash")
                r7.passed = True
        results.append(r7)

    total_time = time.monotonic() - total_start

    # Enrich with trace log data
    for r in results:
        trace_cost, trace_calls = get_session_cost(r.conversation_id)
        if trace_cost > 0:
            r.notes.append(f"Trace log cost: ${trace_cost:.4f} ({trace_calls} calls)")

    write_results(results, total_time)

    # Final summary
    print(f"\n{'='*60}")
    print(f"SMOKE TEST COMPLETE")
    print(f"{'='*60}")
    print(f"Scenarios: {len(results)}")
    print(f"Passed: {sum(1 for r in results if r.passed)}")
    print(f"Failed: {sum(1 for r in results if not r.passed)}")
    print(f"Total time: {total_time:.0f}s")
    print(f"Total cost: ${sum(r.total_cost_usd for r in results):.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="InvestIQ smoke tests")
    parser.add_argument(
        "--scenario", type=int, nargs="*",
        help="Run specific scenario(s) by number (1-7)",
    )
    args = parser.parse_args()

    scenarios = args.scenario if args.scenario else None
    asyncio.run(run_all(scenarios=scenarios))


if __name__ == "__main__":
    main()
