"""Claude Agent SDK hooks — pre/post tool-use logging, cost budgeting, permissions.

Three hooks:
  log_tool_call_pre   — PreToolUse: JSONL trace + cost-budget gating
  log_tool_call_post  — PostToolUse: JSONL trace + failure annotation + validation
  permission_check    — can_use_tool: tiered permission decisions with logging

Cost tracking is per-session, in-memory. Budget resets on process restart.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claude_agent_sdk.types import (
    HookContext,
    HookInput,
    HookJSONOutput,
    PermissionResult,
    PermissionResultAllow,
    PermissionResultDeny,
    ToolPermissionContext,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LOG_DIR = Path("data/logs")
TRACE_FILE = LOG_DIR / "agent_trace.jsonl"

DEFAULT_BUDGET_USD = 0.50

TOOL_COSTS_USD: dict[str, float] = {
    "lookup_company": 0.0,
    "search_corpus": 0.0,
    "calculate_metrics": 0.0,
    "fetch_financials": 0.001,
    "fetch_peers": 0.001,
    "search_news": 0.002,
    "fetch_india_specific": 0.001,
    "fetch_filings": 0.05,
    "fetch_management_commentary": 0.10,
}

EXPENSIVE_TOOLS = frozenset({"fetch_filings", "fetch_management_commentary"})

# Tiered permission levels
ALWAYS_ALLOW_TOOLS = frozenset({"lookup_company", "search_corpus", "calculate_metrics"})
ALLOW_WITH_WARNING_TOOLS = frozenset({
    "fetch_financials", "fetch_peers", "search_news", "fetch_india_specific",
})
EXPLICIT_ALLOW_TOOLS = frozenset({"fetch_filings", "fetch_management_commentary"})

VALID_CURRENCIES = frozenset({"INR", "USD"})


# ---------------------------------------------------------------------------
# Session cost tracking (in-memory, keyed by session_id)
# ---------------------------------------------------------------------------

_session_budgets: dict[str, dict[str, float]] = {}


def _get_session_budget(session_id: str) -> dict[str, float]:
    """Return or initialize the budget tracker for a session."""
    if session_id not in _session_budgets:
        _session_budgets[session_id] = {
            "budget_usd": DEFAULT_BUDGET_USD,
            "spent_usd": 0.0,
        }
    return _session_budgets[session_id]


def reset_session_budget(session_id: str, budget_usd: float | None = None) -> None:
    """Reset a session's cost tracker. Useful for testing or fresh starts."""
    _session_budgets[session_id] = {
        "budget_usd": budget_usd if budget_usd is not None else DEFAULT_BUDGET_USD,
        "spent_usd": 0.0,
    }


def get_session_spent(session_id: str) -> float:
    """Return how much a session has spent so far."""
    return _get_session_budget(session_id)["spent_usd"]


# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def _write_trace(entry: dict[str, Any]) -> None:
    """Append a structured entry to the agent trace JSONL log."""
    try:
        _ensure_log_dir()
        with open(TRACE_FILE, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        logger.debug("Failed to write agent trace log", exc_info=True)


# ---------------------------------------------------------------------------
# 1. PreToolUse hook — log_tool_call_pre
# ---------------------------------------------------------------------------

async def log_tool_call_pre(
    hook_input: HookInput,
    tool_use_id: str | None,
    context: HookContext,
) -> HookJSONOutput:
    """Log every tool call before execution; enforce cost budget on expensive tools."""
    # TypedDict doesn't support isinstance — use discriminator field
    if hook_input.get("hook_event_name") != "PreToolUse":
        return {"continue_": True}

    session_id = hook_input["session_id"]
    tool_name = hook_input["tool_name"]
    args = hook_input["tool_input"]
    agent_name = hook_input.get("agent_type", "main")

    # Record start time for latency calc in post hook
    _pre_timestamps[tool_use_id or ""] = time.monotonic()

    trace_entry: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "phase": "pre",
        "session_id": session_id,
        "agent_name": agent_name,
        "tool_name": tool_name,
        "args": args,
        "parent_turn_id": tool_use_id,
    }

    # Cost estimation for expensive tools
    estimated_cost = TOOL_COSTS_USD.get(tool_name, 0.0)
    if tool_name in EXPENSIVE_TOOLS:
        trace_entry["cost_estimate_usd"] = estimated_cost

        budget = _get_session_budget(session_id)
        remaining = budget["budget_usd"] - budget["spent_usd"]

        if estimated_cost > remaining:
            trace_entry["budget_denied"] = True
            trace_entry["budget_remaining_usd"] = remaining
            _write_trace(trace_entry)

            deny_msg = (
                f"Cost budget exceeded. Tool '{tool_name}' estimated at "
                f"${estimated_cost:.3f} but only ${remaining:.3f} remains "
                f"of the ${budget['budget_usd']:.2f} session budget. "
                f"Proceeding without this data — lower the relevant "
                f"confidence level."
            )
            return {
                "continue_": True,
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": "deny",
                    "permissionDecisionReason": deny_msg,
                },
            }

    _write_trace(trace_entry)

    return {
        "continue_": True,
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "allow",
        },
    }


# Store pre-hook timestamps so post-hook can compute latency
_pre_timestamps: dict[str, float] = {}


# ---------------------------------------------------------------------------
# 2. PostToolUse hook — log_tool_call_post
# ---------------------------------------------------------------------------

async def log_tool_call_post(
    hook_input: HookInput,
    tool_use_id: str | None,
    context: HookContext,
) -> HookJSONOutput:
    """Log tool results, commit cost, annotate failures, validate outputs."""
    # TypedDict doesn't support isinstance — use discriminator field
    if hook_input.get("hook_event_name") != "PostToolUse":
        return {"continue_": True}

    session_id = hook_input["session_id"]
    tool_name = hook_input["tool_name"]
    tool_response = hook_input["tool_response"]

    # Compute latency from pre hook timestamp
    start = _pre_timestamps.pop(tool_use_id or "", None)
    latency_ms = round((time.monotonic() - start) * 1000, 1) if start else None

    # Determine output size
    try:
        output_bytes = len(json.dumps(tool_response, default=str).encode())
    except Exception:
        output_bytes = 0

    # Detect tool-level errors
    error_msg = _extract_error(tool_response)
    success = error_msg is None

    trace_entry: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "phase": "post",
        "session_id": session_id,
        "tool_name": tool_name,
        "latency_ms": latency_ms,
        "success": success,
        "error": error_msg,
        "output_size_bytes": output_bytes,
    }

    # Commit cost on success
    estimated_cost = TOOL_COSTS_USD.get(tool_name, 0.0)
    if success and estimated_cost > 0:
        budget = _get_session_budget(session_id)
        budget["spent_usd"] += estimated_cost
        trace_entry["cost_committed_usd"] = estimated_cost
        trace_entry["budget_spent_usd"] = budget["spent_usd"]

    _write_trace(trace_entry)

    # Build hook output
    additional_context: str | None = None

    # Annotate tool failure for the agent
    if error_msg:
        additional_context = (
            f"TOOL FAILURE NOTICE: {tool_name} returned an error. "
            f"Reason: {error_msg}. Proceed without this data, lower "
            f"the relevant confidence level."
        )

    # Validate structured outputs
    warning = _validate_output(tool_name, tool_response)
    if warning:
        trace_entry_warn: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "phase": "validation_warning",
            "session_id": session_id,
            "tool_name": tool_name,
            "warning": warning,
        }
        _write_trace(trace_entry_warn)
        if additional_context:
            additional_context += f" VALIDATION WARNING: {warning}"
        else:
            additional_context = f"VALIDATION WARNING: {warning}"

    result: HookJSONOutput = {"continue_": True}
    if additional_context:
        result["hookSpecificOutput"] = {
            "hookEventName": "PostToolUse",
            "additionalContext": additional_context,
        }

    return result


def _extract_error(tool_response: Any) -> str | None:
    """Extract an error message from an MCP tool response, if present."""
    if not isinstance(tool_response, dict):
        return None

    # Direct error field
    if "error" in tool_response and isinstance(tool_response["error"], str):
        return tool_response["error"]

    # MCP content format: {"content": [{"type": "text", "text": "..."}]}
    content = tool_response.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    parsed = json.loads(item["text"])
                    if isinstance(parsed, dict) and "error" in parsed:
                        return str(parsed["error"])
                except (json.JSONDecodeError, TypeError):
                    pass

    return None


def _validate_output(tool_name: str, tool_response: Any) -> str | None:
    """Validate structured tool outputs. Returns a warning string or None."""
    if tool_name != "fetch_financials":
        return None

    # Parse MCP content to get the payload
    payload = _parse_mcp_payload(tool_response)
    if payload is None:
        return None

    currency = payload.get("currency")
    if currency is not None and currency not in VALID_CURRENCIES:
        return (
            f"fetch_financials returned unexpected currency '{currency}'. "
            f"Expected one of: {', '.join(sorted(VALID_CURRENCIES))}."
        )

    return None


def _parse_mcp_payload(tool_response: Any) -> dict[str, Any] | None:
    """Extract the parsed JSON payload from an MCP tool response."""
    if not isinstance(tool_response, dict):
        return None

    content = tool_response.get("content")
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                try:
                    parsed = json.loads(item["text"])
                    if isinstance(parsed, dict):
                        return parsed
                except (json.JSONDecodeError, TypeError):
                    pass

    return None


# ---------------------------------------------------------------------------
# 3. can_use_tool hook — permission_check
# ---------------------------------------------------------------------------

async def permission_check(
    tool_name: str,
    tool_input: dict[str, Any],
    context: ToolPermissionContext,
) -> PermissionResult:
    """Tiered permission check for tool usage.

    - Always allow: cheap, local tools (lookup, search_corpus, calculate_metrics)
    - Allow with warning: network calls (fetch_financials, peers, news, india_specific)
    - Explicit allow: expensive tools (fetch_filings, fetch_management_commentary)

    In v1 all tools are allowed — the decision rationale is logged for future
    UX integration (user confirmation prompts).
    """
    decision_rationale: str

    if tool_name in ALWAYS_ALLOW_TOOLS:
        decision_rationale = f"always_allow: {tool_name} is cheap/local"
    elif tool_name in ALLOW_WITH_WARNING_TOOLS:
        decision_rationale = f"allow_with_warning: {tool_name} makes network call"
    elif tool_name in EXPLICIT_ALLOW_TOOLS:
        cost = TOOL_COSTS_USD.get(tool_name, 0)
        decision_rationale = (
            f"explicit_allow: {tool_name} is expensive "
            f"(~${cost:.3f}), auto-approved in v1"
        )
    else:
        decision_rationale = f"allow_unknown: {tool_name} not in tiered list, defaulting to allow"

    # Log the permission decision
    trace_entry: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "phase": "permission",
        "tool_name": tool_name,
        "args": tool_input,
        "decision": "allow",
        "rationale": decision_rationale,
    }
    _write_trace(trace_entry)

    return PermissionResultAllow(behavior="allow")
