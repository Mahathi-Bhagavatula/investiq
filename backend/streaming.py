"""SSE streaming utilities — translates ConversationEvents into SSE frames.

Uses sse-starlette for automatic Content-Type, ping keep-alives, and
client disconnect detection.
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import asdict
from typing import Any

from starlette.requests import Request

from agent.runtime import (
    ConversationEvent,
    ErrorEvent,
    ResultEvent,
    SubagentEvent,
    TextEvent,
    ToolResultEvent,
    ToolUseEvent,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Event type mapping
# ---------------------------------------------------------------------------

_EVENT_TYPE_MAP: dict[type, str] = {
    TextEvent: "text",
    ToolUseEvent: "tool_use",
    ToolResultEvent: "tool_result",
    SubagentEvent: "subagent",
    ResultEvent: "result",
    ErrorEvent: "error",
}


def format_sse_event(event: ConversationEvent) -> dict[str, str]:
    """Serialize a ConversationEvent to an SSE-compatible dict.

    Returns ``{"event": "<type>", "data": "<json>"}`` suitable for
    ``sse-starlette``'s ``EventSourceResponse``.
    """
    event_type = _EVENT_TYPE_MAP.get(type(event), "unknown")
    data: dict[str, Any] = asdict(event)  # type: ignore[arg-type]
    return {"event": event_type, "data": json.dumps(data, default=str)}


# ---------------------------------------------------------------------------
# Stream response helper
# ---------------------------------------------------------------------------


async def _event_generator(
    request: Request,
    event_iterator: AsyncIterator[ConversationEvent],
) -> AsyncIterator[dict[str, str]]:
    """Yield formatted SSE dicts, with disconnect detection and done sentinel."""
    try:
        async for event in event_iterator:
            if await request.is_disconnected():
                logger.debug("Client disconnected mid-stream")
                return
            yield format_sse_event(event)
    except Exception as exc:
        logger.error("SSE stream error: %s", exc, exc_info=True)
        yield {
            "event": "error",
            "data": json.dumps({"message": str(exc), "is_fatal": True}),
        }

    # Always send done sentinel so clients know the stream is complete
    yield {"event": "done", "data": "{}"}


async def sse_stream_response(
    request: Request,
    event_iterator: AsyncIterator[ConversationEvent],
) -> Any:
    """Wrap an async ConversationEvent iterator in an EventSourceResponse.

    Sets appropriate headers for SSE proxying (no buffering, keep-alive).
    """
    from sse_starlette.sse import EventSourceResponse

    return EventSourceResponse(
        _event_generator(request, event_iterator),
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
