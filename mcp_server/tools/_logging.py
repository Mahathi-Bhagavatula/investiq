"""Structured tool-call logger — writes to data/logs/tool_calls.jsonl.

Each tool invocation is logged with timestamp, tool name, arguments,
latency, and success/error status. Used by the eval harness.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

LOG_DIR = Path("data/logs")
LOG_FILE = LOG_DIR / "tool_calls.jsonl"


def _ensure_log_dir() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def log_tool_call(
    tool_name: str,
    args: dict[str, Any],
    result: dict[str, Any],
    start_time: float,
    error: str | None = None,
) -> None:
    """Append a structured log entry for a tool invocation."""
    elapsed_ms = (time.monotonic() - start_time) * 1000
    entry = {
        "timestamp": datetime.now(UTC).isoformat(),
        "tool_name": tool_name,
        "args": args,
        "latency_ms": round(elapsed_ms, 1),
        "success": error is None,
        "error": error,
    }
    try:
        _ensure_log_dir()
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry, default=str) + "\n")
    except Exception:
        logger.debug("Failed to write tool call log", exc_info=True)


def _text_result(data: dict[str, Any]) -> dict[str, Any]:
    """Wrap a dict as an MCP text content response."""
    return {"content": [{"type": "text", "text": json.dumps(data, default=str)}]}


def _error_result(message: str) -> dict[str, Any]:
    """Return an MCP error response the agent can reason over."""
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message, "data_unavailable": True})}],
        "is_error": True,
    }
