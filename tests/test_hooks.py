"""Tests for agent/hooks.py — PreToolUse, PostToolUse, and can_use_tool hooks."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolate_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect trace logs to tmp_path and reset session budgets between tests."""
    import agent.hooks as hooks_mod

    monkeypatch.setattr(hooks_mod, "LOG_DIR", tmp_path)
    monkeypatch.setattr(hooks_mod, "TRACE_FILE", tmp_path / "agent_trace.jsonl")
    hooks_mod._session_budgets.clear()
    hooks_mod._pre_timestamps.clear()


def _read_traces(tmp_path: Path) -> list[dict]:
    """Read all JSONL entries from the test trace file."""
    trace_file = tmp_path / "agent_trace.jsonl"
    if not trace_file.exists():
        return []
    lines = trace_file.read_text().strip().split("\n")
    return [json.loads(line) for line in lines if line.strip()]


def _make_pre_input(
    tool_name: str = "fetch_financials",
    args: dict | None = None,
    session_id: str = "test-session",
    tool_use_id: str = "tu_001",
) -> dict:
    """Build a minimal PreToolUseHookInput dict."""
    return {
        "hook_event_name": "PreToolUse",
        "session_id": session_id,
        "transcript_path": "/tmp/transcript.jsonl",
        "cwd": "/tmp",
        "tool_name": tool_name,
        "tool_input": args or {"entity_id": "IN-NSE:RELIANCE"},
        "tool_use_id": tool_use_id,
    }


def _make_post_input(
    tool_name: str = "fetch_financials",
    tool_response: dict | None = None,
    session_id: str = "test-session",
    tool_use_id: str = "tu_001",
) -> dict:
    """Build a minimal PostToolUseHookInput dict."""
    if tool_response is None:
        tool_response = {
            "content": [{"type": "text", "text": json.dumps({"currency": "INR", "core": {}})}],
        }
    return {
        "hook_event_name": "PostToolUse",
        "session_id": session_id,
        "transcript_path": "/tmp/transcript.jsonl",
        "cwd": "/tmp",
        "tool_name": tool_name,
        "tool_input": {"entity_id": "IN-NSE:RELIANCE"},
        "tool_response": tool_response,
        "tool_use_id": tool_use_id,
    }


def _make_context() -> dict:
    return {"signal": None}


# ---------------------------------------------------------------------------
# PreToolUse hook tests
# ---------------------------------------------------------------------------


async def test_pre_hook_logs_correctly(tmp_path: Path) -> None:
    """PreToolUse writes a trace entry with expected fields."""
    from agent.hooks import log_tool_call_pre

    hook_input = _make_pre_input(tool_name="lookup_company")
    result = await log_tool_call_pre(hook_input, "tu_001", _make_context())

    assert result.get("continue_") is True
    hso = result.get("hookSpecificOutput", {})
    assert hso.get("permissionDecision") == "allow"

    traces = _read_traces(tmp_path)
    assert len(traces) == 1
    entry = traces[0]
    assert entry["phase"] == "pre"
    assert entry["session_id"] == "test-session"
    assert entry["tool_name"] == "lookup_company"
    assert "timestamp" in entry
    assert entry["parent_turn_id"] == "tu_001"


async def test_pre_hook_expensive_tool_logs_cost_estimate(tmp_path: Path) -> None:
    """Expensive tools get a cost_estimate_usd in the trace."""
    from agent.hooks import log_tool_call_pre

    hook_input = _make_pre_input(tool_name="fetch_management_commentary")
    await log_tool_call_pre(hook_input, "tu_002", _make_context())

    traces = _read_traces(tmp_path)
    assert traces[0]["cost_estimate_usd"] == 0.10


async def test_pre_hook_budget_cap_denies(tmp_path: Path) -> None:
    """When cost exceeds remaining budget, the hook denies the call."""
    from agent.hooks import log_tool_call_pre, reset_session_budget

    # Set a very tight budget
    reset_session_budget("test-session", budget_usd=0.01)

    hook_input = _make_pre_input(tool_name="fetch_management_commentary")
    result = await log_tool_call_pre(hook_input, "tu_003", _make_context())

    hso = result.get("hookSpecificOutput", {})
    assert hso.get("permissionDecision") == "deny"
    assert "budget exceeded" in hso.get("permissionDecisionReason", "").lower()

    traces = _read_traces(tmp_path)
    assert traces[0]["budget_denied"] is True


async def test_pre_hook_budget_allows_when_sufficient(tmp_path: Path) -> None:
    """When budget is sufficient, expensive tools are allowed."""
    from agent.hooks import log_tool_call_pre, reset_session_budget

    reset_session_budget("test-session", budget_usd=1.00)

    hook_input = _make_pre_input(tool_name="fetch_filings")
    result = await log_tool_call_pre(hook_input, "tu_004", _make_context())

    hso = result.get("hookSpecificOutput", {})
    assert hso.get("permissionDecision") == "allow"


async def test_pre_hook_ignores_non_pre_input() -> None:
    """Non-PreToolUseHookInput is passed through."""
    from agent.hooks import log_tool_call_pre

    # Send a PostToolUse input — should be ignored
    post_input = _make_post_input()
    result = await log_tool_call_pre(post_input, "tu_005", _make_context())
    assert result == {"continue_": True}


# ---------------------------------------------------------------------------
# PostToolUse hook tests
# ---------------------------------------------------------------------------


async def test_post_hook_logs_correctly_with_latency(tmp_path: Path) -> None:
    """PostToolUse writes latency, success, output_size_bytes."""
    from agent.hooks import _pre_timestamps, log_tool_call_post

    import time
    _pre_timestamps["tu_010"] = time.monotonic() - 0.150  # simulate 150ms ago

    hook_input = _make_post_input(tool_use_id="tu_010")
    result = await log_tool_call_post(hook_input, "tu_010", _make_context())

    assert result.get("continue_") is True

    traces = _read_traces(tmp_path)
    assert len(traces) == 1
    entry = traces[0]
    assert entry["phase"] == "post"
    assert entry["success"] is True
    assert entry["error"] is None
    assert entry["latency_ms"] >= 100  # at least 100ms
    assert entry["output_size_bytes"] > 0


async def test_post_hook_commits_cost(tmp_path: Path) -> None:
    """Successful tool calls commit their cost to the session budget."""
    from agent.hooks import get_session_spent, log_tool_call_post, reset_session_budget

    reset_session_budget("test-session", budget_usd=1.00)

    hook_input = _make_post_input(tool_name="fetch_financials")
    await log_tool_call_post(hook_input, "tu_011", _make_context())

    assert get_session_spent("test-session") == pytest.approx(0.001)

    traces = _read_traces(tmp_path)
    assert traces[0]["cost_committed_usd"] == 0.001


async def test_post_hook_tool_failure_annotation(tmp_path: Path) -> None:
    """When a tool returns an error, the hook annotates the context."""
    from agent.hooks import log_tool_call_post

    error_response = {
        "content": [{"type": "text", "text": json.dumps({"error": "Connection refused"})}],
        "is_error": True,
    }
    hook_input = _make_post_input(tool_response=error_response)
    result = await log_tool_call_post(hook_input, "tu_012", _make_context())

    hso = result.get("hookSpecificOutput", {})
    ctx = hso.get("additionalContext", "")
    assert "TOOL FAILURE NOTICE" in ctx
    assert "fetch_financials" in ctx
    assert "Connection refused" in ctx
    assert "confidence level" in ctx.lower()

    traces = _read_traces(tmp_path)
    assert traces[0]["success"] is False
    assert traces[0]["error"] == "Connection refused"


async def test_post_hook_no_cost_on_failure(tmp_path: Path) -> None:
    """Failed tool calls do not commit cost."""
    from agent.hooks import get_session_spent, log_tool_call_post, reset_session_budget

    reset_session_budget("test-session", budget_usd=1.00)

    error_response = {
        "content": [{"type": "text", "text": json.dumps({"error": "timeout"})}],
    }
    hook_input = _make_post_input(tool_name="fetch_filings", tool_response=error_response)
    await log_tool_call_post(hook_input, "tu_013", _make_context())

    assert get_session_spent("test-session") == 0.0


async def test_post_hook_validates_currency(tmp_path: Path) -> None:
    """fetch_financials with unexpected currency triggers a validation warning."""
    from agent.hooks import log_tool_call_post

    bad_response = {
        "content": [{"type": "text", "text": json.dumps({"currency": "EUR", "core": {}})}],
    }
    hook_input = _make_post_input(tool_name="fetch_financials", tool_response=bad_response)
    result = await log_tool_call_post(hook_input, "tu_014", _make_context())

    hso = result.get("hookSpecificOutput", {})
    ctx = hso.get("additionalContext", "")
    assert "VALIDATION WARNING" in ctx
    assert "EUR" in ctx

    # Should also write a validation_warning trace entry
    traces = _read_traces(tmp_path)
    warnings = [t for t in traces if t.get("phase") == "validation_warning"]
    assert len(warnings) == 1
    assert "EUR" in warnings[0]["warning"]


async def test_post_hook_valid_currency_no_warning(tmp_path: Path) -> None:
    """fetch_financials with valid currency does not trigger warnings."""
    from agent.hooks import log_tool_call_post

    ok_response = {
        "content": [{"type": "text", "text": json.dumps({"currency": "USD", "core": {}})}],
    }
    hook_input = _make_post_input(tool_name="fetch_financials", tool_response=ok_response)
    result = await log_tool_call_post(hook_input, "tu_015", _make_context())

    hso = result.get("hookSpecificOutput")
    # No additionalContext means no hookSpecificOutput at all
    assert hso is None or hso.get("additionalContext") is None


async def test_post_hook_ignores_non_post_input() -> None:
    """Non-PostToolUseHookInput is passed through."""
    from agent.hooks import log_tool_call_post

    pre_input = _make_pre_input()
    result = await log_tool_call_post(pre_input, "tu_016", _make_context())
    assert result == {"continue_": True}


# ---------------------------------------------------------------------------
# can_use_tool (permission_check) tests
# ---------------------------------------------------------------------------


async def test_permission_always_allow_tools(tmp_path: Path) -> None:
    """Cheap/local tools get PermissionResultAllow."""
    from agent.hooks import permission_check

    for tool in ("lookup_company", "search_corpus", "calculate_metrics"):
        result = await permission_check(tool, {}, _make_permission_context())
        assert result.behavior == "allow"

    traces = _read_traces(tmp_path)
    always_traces = [t for t in traces if "always_allow" in t.get("rationale", "")]
    assert len(always_traces) == 3


async def test_permission_allow_with_warning_tools(tmp_path: Path) -> None:
    """Network tools get allowed but with a warning rationale."""
    from agent.hooks import permission_check

    for tool in ("fetch_financials", "fetch_peers", "search_news", "fetch_india_specific"):
        result = await permission_check(tool, {}, _make_permission_context())
        assert result.behavior == "allow"

    traces = _read_traces(tmp_path)
    warning_traces = [t for t in traces if "allow_with_warning" in t.get("rationale", "")]
    assert len(warning_traces) == 4


async def test_permission_explicit_allow_tools(tmp_path: Path) -> None:
    """Expensive tools get allowed (v1) with explicit_allow rationale."""
    from agent.hooks import permission_check

    for tool in ("fetch_filings", "fetch_management_commentary"):
        result = await permission_check(tool, {"entity_id": "IN-NSE:RELIANCE"}, _make_permission_context())
        assert result.behavior == "allow"

    traces = _read_traces(tmp_path)
    explicit_traces = [t for t in traces if "explicit_allow" in t.get("rationale", "")]
    assert len(explicit_traces) == 2
    # Verify cost is mentioned in rationale
    for t in explicit_traces:
        assert "$" in t["rationale"]


async def test_permission_unknown_tool(tmp_path: Path) -> None:
    """Unknown tools default to allow with appropriate rationale."""
    from agent.hooks import permission_check

    result = await permission_check("some_new_tool", {}, _make_permission_context())
    assert result.behavior == "allow"

    traces = _read_traces(tmp_path)
    assert "allow_unknown" in traces[0]["rationale"]


async def test_permission_logs_args(tmp_path: Path) -> None:
    """Permission decisions log the tool args."""
    from agent.hooks import permission_check

    args = {"entity_id": "US:TSLA", "num_quarters": 4}
    await permission_check("fetch_filings", args, _make_permission_context())

    traces = _read_traces(tmp_path)
    assert traces[0]["args"] == args


# ---------------------------------------------------------------------------
# Integration: pre + post budget flow
# ---------------------------------------------------------------------------


async def test_budget_flow_across_pre_and_post(tmp_path: Path) -> None:
    """Full flow: pre allows, post commits cost, pre denies when over budget."""
    from agent.hooks import (
        get_session_spent,
        log_tool_call_post,
        log_tool_call_pre,
        reset_session_budget,
    )

    reset_session_budget("flow-session", budget_usd=0.12)

    # First call: fetch_management_commentary ($0.10) — should be allowed
    pre_input1 = _make_pre_input(
        tool_name="fetch_management_commentary",
        session_id="flow-session",
        tool_use_id="tu_f1",
    )
    result1 = await log_tool_call_pre(pre_input1, "tu_f1", _make_context())
    assert result1["hookSpecificOutput"]["permissionDecision"] == "allow"

    # Simulate success — post commits cost
    post_input1 = _make_post_input(
        tool_name="fetch_management_commentary",
        session_id="flow-session",
        tool_use_id="tu_f1",
    )
    await log_tool_call_post(post_input1, "tu_f1", _make_context())
    assert get_session_spent("flow-session") == pytest.approx(0.10)

    # Second call: fetch_filings ($0.05) — should be denied ($0.02 remaining)
    pre_input2 = _make_pre_input(
        tool_name="fetch_filings",
        session_id="flow-session",
        tool_use_id="tu_f2",
    )
    result2 = await log_tool_call_pre(pre_input2, "tu_f2", _make_context())
    assert result2["hookSpecificOutput"]["permissionDecision"] == "deny"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_permission_context() -> ToolPermissionContext:
    from claude_agent_sdk.types import ToolPermissionContext
    return ToolPermissionContext()
