"""Claude Agent SDK runtime wrapper.

Manages ClaudeSDKClient sessions, hooks, and integration with the LangGraph
state machine. Each research brief runs as a single session; follow-up Q&A
continues the same session.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from uuid import uuid4

from claude_agent_sdk import (
    AgentDefinition,
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    HookMatcher,
    ResultMessage,
    TaskNotificationMessage,
    TaskStartedMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from agent.hooks import log_tool_call_post, log_tool_call_pre, permission_check
from mcp_server.server import create_investiq_mcp_server
from storage.sqlite_db import DEFAULT_DB_PATH, SQLiteDB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root (investiq/)
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Model mapping
# ---------------------------------------------------------------------------

MODEL_MAP: dict[str, str] = {
    "sonnet": "claude-sonnet-4-5-20250514",
    "opus": "claude-opus-4-5-20250805",
    "inherit": "",
}

# ---------------------------------------------------------------------------
# Stage inference from subagent names
# ---------------------------------------------------------------------------

_STAGE_MAP: dict[str, str] = {
    "intake": "intake",
    "lookup": "lookup",
    "fundamentals": "research",
    "risks": "research",
    "peers": "research",
    "synthesizer": "synthesis",
    "opinion": "opinion",
    "followup_router": "followup",
}


# ---------------------------------------------------------------------------
# Conversation event types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TextEvent:
    """Streamed text fragment from the assistant."""

    text: str
    agent_name: str = "orchestrator"


@dataclass(frozen=True)
class ToolUseEvent:
    """A tool was invoked."""

    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    agent_name: str = "orchestrator"


@dataclass(frozen=True)
class ToolResultEvent:
    """Result returned from a tool execution."""

    tool_use_id: str
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class SubagentEvent:
    """A subagent started, progressed, or completed."""

    agent_name: str
    status: str  # "started" | "completed" | "failed" | "stopped"
    description: str = ""


@dataclass(frozen=True)
class ResultEvent:
    """Final result of a query turn."""

    session_id: str
    cost_usd: float
    num_turns: int
    duration_ms: int
    stop_reason: str | None = None


@dataclass(frozen=True)
class ErrorEvent:
    """Something went wrong."""

    message: str
    is_fatal: bool = False


ConversationEvent = (
    TextEvent | ToolUseEvent | ToolResultEvent | SubagentEvent | ResultEvent | ErrorEvent
)


# ---------------------------------------------------------------------------
# Workflow state — persisted as state_json in SQLite
# ---------------------------------------------------------------------------


@dataclass
class WorkflowState:
    """Tracks the current stage and intermediate results of the pipeline."""

    stage: str = "idle"
    intake_result: dict[str, Any] | None = None
    lookup_result: dict[str, Any] | None = None
    specialist_results: dict[str, str] = field(default_factory=dict)
    final_brief: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "intake_result": self.intake_result,
            "lookup_result": self.lookup_result,
            "specialist_results": self.specialist_results,
            "final_brief": self.final_brief,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> WorkflowState:
        return cls(
            stage=d.get("stage", "idle"),
            intake_result=d.get("intake_result"),
            lookup_result=d.get("lookup_result"),
            specialist_results=d.get("specialist_results", {}),
            final_brief=d.get("final_brief"),
        )


# ---------------------------------------------------------------------------
# Summary / detail models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConversationSummary:
    conversation_id: str
    entity_id: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class ConversationDetail:
    conversation_id: str
    entity_id: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]]
    brief_context: str
    cached_tool_results: dict[str, Any]
    workflow_state: WorkflowState


# ---------------------------------------------------------------------------
# Agent definition loader
# ---------------------------------------------------------------------------


def _parse_agent_md(path: Path) -> tuple[str, AgentDefinition]:
    """Parse a .claude/agents/*.md file into (name, AgentDefinition).

    Frontmatter is simple YAML between ``---`` fences.
    """
    text = path.read_text()

    if not text.startswith("---"):
        msg = f"No frontmatter in {path}"
        raise ValueError(msg)

    parts = text.split("---", 2)
    if len(parts) < 3:
        msg = f"Malformed frontmatter in {path}"
        raise ValueError(msg)

    frontmatter_raw = parts[1].strip()
    body = parts[2].strip()

    meta: dict[str, Any] = {}
    for line in frontmatter_raw.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        match = re.match(r"^(\w+)\s*:\s*(.*)$", line)
        if not match:
            continue
        key = match.group(1)
        value: Any = match.group(2).strip()

        # Strip inline comments (e.g. "[]  # No tools — pure conversation")
        value = re.sub(r"\s+#.*$", "", value)

        # Parse list values: [a, b, c] or []
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            value = [v.strip() for v in inner.split(",") if v.strip()] if inner else []
        meta[key] = value

    name = meta.get("name", path.stem)
    model_short = meta.get("model", "sonnet")
    model = MODEL_MAP.get(model_short, model_short) or None
    tools: list[str] = meta.get("tools", [])

    return name, AgentDefinition(
        description=meta.get("description", ""),
        prompt=body,
        model=model,
        mcpServers=["investiq"] if tools else None,
    )


def load_agent_definitions(
    agents_dir: Path | None = None,
) -> dict[str, AgentDefinition]:
    """Load all subagent definitions from .claude/agents/ markdown files."""
    if agents_dir is None:
        agents_dir = _PROJECT_ROOT / ".claude" / "agents"

    if not agents_dir.is_dir():
        logger.warning("Agents directory not found: %s", agents_dir)
        return {}

    definitions: dict[str, AgentDefinition] = {}
    for md_file in sorted(agents_dir.glob("*.md")):
        try:
            name, defn = _parse_agent_md(md_file)
            definitions[name] = defn
        except Exception:
            logger.warning("Failed to parse agent file: %s", md_file, exc_info=True)

    return definitions


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class InvestIQOrchestrator:
    """Top-level orchestrator managing agent sessions and state.

    Usage::

        orch = InvestIQOrchestrator()
        cid = await orch.start_conversation()

        async for event in orch.send_user_message(cid, "Analyze RELIANCE"):
            print(event)
    """

    def __init__(
        self,
        db_path: Path = DEFAULT_DB_PATH,
        agents_dir: Path | None = None,
    ) -> None:
        self._db_path = db_path
        self._mcp_server = create_investiq_mcp_server()
        self._agents = load_agent_definitions(agents_dir)
        self._orchestrator_prompt = self._load_orchestrator_prompt()

    # ------------------------------------------------------------------ #
    # Prompt loading
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_orchestrator_prompt() -> str:
        path = Path(__file__).resolve().parent / "prompts" / "orchestrator.md"
        return path.read_text()

    def _build_system_prompt(
        self,
        with_opinion: bool,
        is_first_turn: bool,
    ) -> str:
        prompt = self._orchestrator_prompt

        if with_opinion:
            prompt += (
                "\n\nOPINION MODE ACTIVE: The user has requested a directional "
                "opinion. After the synthesizer completes the brief, invoke the "
                "`opinion` subagent to produce a directional view."
            )

        if not is_first_turn:
            prompt += (
                "\n\nFOLLOW-UP TURN: This is a follow-up question — the initial "
                "brief has already been generated. Use the `followup_router` "
                "subagent to handle this message. Do NOT re-run the full pipeline."
            )

        return prompt

    # ------------------------------------------------------------------ #
    # Conversation lifecycle
    # ------------------------------------------------------------------ #

    async def start_conversation(self, entity_id: str = "") -> str:
        """Create a new conversation. Returns the conversation_id (UUID)."""
        conversation_id = str(uuid4())
        async with SQLiteDB(self._db_path) as db:
            await db.create_conversation(conversation_id, entity_id=entity_id)
        return conversation_id

    async def send_user_message(
        self,
        conversation_id: str,
        message: str,
        with_opinion: bool = False,
    ) -> AsyncIterator[ConversationEvent]:
        """Send a user message and stream events back.

        First turn triggers the full intake-to-synthesis pipeline.
        Subsequent turns route through the follow-up router.

        Exceptions are NOT swallowed — they propagate to the caller after
        yielding an ErrorEvent.
        """
        # 1. Load conversation state
        async with SQLiteDB(self._db_path) as db:
            state = await db.get_conversation(conversation_id)

        if state is None:
            yield ErrorEvent(
                message=f"Conversation {conversation_id} not found",
                is_fatal=True,
            )
            return

        is_first_turn = len(state["messages"]) == 0
        system_prompt = self._build_system_prompt(with_opinion, is_first_turn)

        # 2. Build SDK options
        options = self._build_options(
            conversation_id=conversation_id,
            system_prompt=system_prompt,
            is_first_turn=is_first_turn,
        )

        # 3. Initialise workflow tracker from persisted state
        wf = WorkflowState.from_dict(state.get("state_json") or {})
        if is_first_turn:
            wf.stage = "intake"

        # 4. Run the agent and stream events
        collected_text: list[str] = []
        try:
            async with ClaudeSDKClient(options=options) as client:
                await client.query(message)
                async for msg in client.receive_response():
                    for event in _translate_event(msg):
                        # Track workflow state from subagent events
                        _update_workflow(wf, event)

                        if isinstance(event, TextEvent):
                            collected_text.append(event.text)
                        yield event

                        # Persist state at stage boundaries
                        if isinstance(event, SubagentEvent):
                            await self._persist_state(conversation_id, wf)

        except Exception as exc:
            logger.error("Agent session failed: %s", exc, exc_info=True)
            yield ErrorEvent(message=str(exc), is_fatal=True)
            raise

        # 5. Final persist: messages + brief + workflow state
        brief_text = "".join(collected_text)
        if brief_text:
            wf.final_brief = brief_text[:50_000]
        if is_first_turn:
            wf.stage = "complete"

        await self._persist_turn(
            conversation_id, state, message, brief_text, is_first_turn, wf,
        )

    def _build_options(
        self,
        conversation_id: str,
        system_prompt: str,
        is_first_turn: bool,
    ) -> ClaudeAgentOptions:
        """Assemble ClaudeAgentOptions for a query turn."""
        return ClaudeAgentOptions(
            system_prompt=system_prompt,
            model="claude-sonnet-4-5-20250514",
            mcp_servers={"investiq": self._mcp_server},
            hooks={
                "PreToolUse": [
                    HookMatcher(matcher=None, hooks=[log_tool_call_pre]),
                ],
                "PostToolUse": [
                    HookMatcher(matcher=None, hooks=[log_tool_call_post]),
                ],
            },
            can_use_tool=permission_check,
            permission_mode="bypassPermissions",
            cwd=str(_PROJECT_ROOT),
            agents=self._agents,
            session_id=conversation_id if is_first_turn else None,
            resume=conversation_id if not is_first_turn else None,
            setting_sources=["project"],
            max_turns=30,
        )

    async def _persist_state(
        self,
        conversation_id: str,
        wf: WorkflowState,
    ) -> None:
        """Write workflow state to SQLite at a stage boundary."""
        try:
            async with SQLiteDB(self._db_path) as db:
                await db.update_conversation(
                    conversation_id, state_json=wf.to_dict(),
                )
        except Exception:
            logger.debug("Failed to persist mid-stream state", exc_info=True)

    async def _persist_turn(
        self,
        conversation_id: str,
        state: dict[str, Any],
        user_message: str,
        assistant_text: str,
        is_first_turn: bool,
        wf: WorkflowState,
    ) -> None:
        """Append the turn to conversation state in SQLite."""
        messages: list[dict[str, str]] = state["messages"]
        messages.append({"role": "user", "content": user_message})
        messages.append({"role": "assistant", "content": assistant_text})

        updates: dict[str, Any] = {
            "messages": messages,
            "state_json": wf.to_dict(),
        }

        # On first turn, store the brief as context for follow-ups
        if is_first_turn and assistant_text:
            updates["brief_context"] = assistant_text[:10_000]

        try:
            async with SQLiteDB(self._db_path) as db:
                await db.update_conversation(conversation_id, **updates)
        except Exception:
            logger.error(
                "Failed to persist turn for %s", conversation_id, exc_info=True,
            )

    # ------------------------------------------------------------------ #
    # Read-only accessors
    # ------------------------------------------------------------------ #

    async def list_conversations(self, limit: int = 20) -> list[ConversationSummary]:
        """List recent conversations."""
        async with SQLiteDB(self._db_path) as db:
            rows = await db.list_conversations(limit=limit)
        return [
            ConversationSummary(
                conversation_id=r["session_id"],
                entity_id=r["entity_id"],
                created_at=r["created_at"],
                updated_at=r["updated_at"],
            )
            for r in rows
        ]

    async def get_conversation(self, conversation_id: str) -> ConversationDetail | None:
        """Full conversation history + state."""
        async with SQLiteDB(self._db_path) as db:
            state = await db.get_conversation(conversation_id)
        if state is None:
            return None
        return ConversationDetail(
            conversation_id=state["session_id"],
            entity_id=state["entity_id"],
            created_at=state["created_at"],
            updated_at=state["updated_at"],
            messages=state["messages"],
            brief_context=state["brief_context"],
            cached_tool_results=state["cached_tool_results"],
            workflow_state=WorkflowState.from_dict(state.get("state_json") or {}),
        )


# ---------------------------------------------------------------------------
# Event translation
# ---------------------------------------------------------------------------


def _translate_event(msg: Any) -> list[ConversationEvent]:
    """Convert an SDK Message into zero or more ConversationEvents."""
    events: list[ConversationEvent] = []

    if isinstance(msg, AssistantMessage):
        for block in msg.content:
            if isinstance(block, TextBlock):
                events.append(TextEvent(text=block.text))
            elif isinstance(block, ToolUseBlock):
                events.append(ToolUseEvent(
                    tool_name=block.name,
                    tool_input=block.input,
                    tool_use_id=block.id,
                ))
            elif isinstance(block, ToolResultBlock):
                content = block.content
                if isinstance(content, list):
                    # MCP-style [{type: text, text: "..."}]
                    content = " ".join(
                        item.get("text", "") for item in content
                        if isinstance(item, dict)
                    )
                events.append(ToolResultEvent(
                    tool_use_id=block.tool_use_id,
                    content=str(content or ""),
                    is_error=bool(block.is_error),
                ))

    elif isinstance(msg, UserMessage):
        # Tool results come back as UserMessage content blocks
        content = msg.content
        if isinstance(content, list):
            for block in content:
                if isinstance(block, ToolResultBlock):
                    text = block.content
                    if isinstance(text, list):
                        text = " ".join(
                            item.get("text", "") for item in text
                            if isinstance(item, dict)
                        )
                    events.append(ToolResultEvent(
                        tool_use_id=block.tool_use_id,
                        content=str(text or ""),
                        is_error=bool(block.is_error),
                    ))

    elif isinstance(msg, TaskStartedMessage):
        events.append(SubagentEvent(
            agent_name=getattr(msg, "task_type", "") or "subagent",
            status="started",
            description=msg.description,
        ))

    elif isinstance(msg, TaskNotificationMessage):
        events.append(SubagentEvent(
            agent_name=msg.summary[:60] if msg.summary else "subagent",
            status=msg.status,
            description=msg.summary,
        ))

    elif isinstance(msg, ResultMessage):
        events.append(ResultEvent(
            session_id=msg.session_id,
            cost_usd=msg.total_cost_usd or 0.0,
            num_turns=msg.num_turns,
            duration_ms=msg.duration_ms,
            stop_reason=msg.stop_reason,
        ))

    return events


# ---------------------------------------------------------------------------
# Workflow state tracking
# ---------------------------------------------------------------------------


def _update_workflow(wf: WorkflowState, event: ConversationEvent) -> None:
    """Update workflow state based on a ConversationEvent."""
    if not isinstance(event, SubagentEvent):
        return

    agent = event.agent_name

    if event.status == "started":
        new_stage = _STAGE_MAP.get(agent)
        if new_stage:
            wf.stage = new_stage

    elif event.status in ("completed", "failed"):
        wf.specialist_results[agent] = event.status
