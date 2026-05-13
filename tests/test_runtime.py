"""Tests for agent/runtime.py — orchestrator, agent parsing, event translation."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent.hooks import log_tool_call_post, log_tool_call_pre, permission_check
from agent.runtime import (
    ConversationDetail,
    ConversationSummary,
    ErrorEvent,
    ResultEvent,
    SubagentEvent,
    TextEvent,
    ToolResultEvent,
    ToolUseEvent,
    WorkflowState,
    _parse_agent_md,
    _translate_event,
    _update_workflow,
    load_agent_definitions,
)


# ---------------------------------------------------------------------------
# Agent definition parsing
# ---------------------------------------------------------------------------


def test_parse_agent_md_basic(tmp_path: Path) -> None:
    """Parses a well-formed agent .md file."""
    md = tmp_path / "test_agent.md"
    md.write_text(textwrap.dedent("""\
        ---
        name: test_agent
        description: A test agent for unit tests
        model: sonnet
        tools: [lookup_company, search_corpus]
        ---

        You are a test agent. Do test things.
    """))

    name, defn = _parse_agent_md(md)

    assert name == "test_agent"
    assert defn.description == "A test agent for unit tests"
    assert defn.model == "claude-sonnet-4-5-20250514"
    assert defn.mcpServers == ["investiq"]
    assert "test agent" in defn.prompt


def test_parse_agent_md_empty_tools(tmp_path: Path) -> None:
    """Agent with empty tools list gets no MCP servers."""
    md = tmp_path / "no_tools.md"
    md.write_text(textwrap.dedent("""\
        ---
        name: intake
        description: Intake agent
        model: sonnet
        tools: []
        ---

        You are the intake agent.
    """))

    name, defn = _parse_agent_md(md)

    assert name == "intake"
    assert defn.mcpServers is None


def test_parse_agent_md_opus_model(tmp_path: Path) -> None:
    """Model 'opus' maps to claude-opus model string."""
    md = tmp_path / "synth.md"
    md.write_text(textwrap.dedent("""\
        ---
        name: synthesizer
        description: Writes briefs
        model: opus
        tools: []
        ---

        You are the synthesizer.
    """))

    _, defn = _parse_agent_md(md)
    assert defn.model == "claude-opus-4-5-20250805"


def test_parse_agent_md_inline_comments(tmp_path: Path) -> None:
    """Inline comments in frontmatter are stripped."""
    md = tmp_path / "commented.md"
    md.write_text(textwrap.dedent("""\
        ---
        name: intake
        description: Intake agent with comments
        model: sonnet
        tools: []  # No tools — pure conversation
        ---

        Body text.
    """))

    name, defn = _parse_agent_md(md)
    assert name == "intake"
    assert defn.mcpServers is None


def test_parse_agent_md_no_frontmatter(tmp_path: Path) -> None:
    """Files without frontmatter raise ValueError."""
    md = tmp_path / "bad.md"
    md.write_text("No frontmatter here.")

    with pytest.raises(ValueError, match="No frontmatter"):
        _parse_agent_md(md)


def test_load_agent_definitions_from_project() -> None:
    """Loads all 8 agents from the project's .claude/agents/ directory."""
    agents = load_agent_definitions()

    assert len(agents) == 8
    expected_names = {
        "intake", "lookup", "fundamentals", "risks", "peers",
        "synthesizer", "opinion", "followup_router",
    }
    assert set(agents.keys()) == expected_names

    # Verify tool assignment patterns
    assert agents["intake"].mcpServers is None
    assert agents["synthesizer"].mcpServers is None
    assert agents["opinion"].mcpServers is None
    assert agents["lookup"].mcpServers == ["investiq"]
    assert agents["fundamentals"].mcpServers == ["investiq"]
    assert agents["risks"].mcpServers == ["investiq"]
    assert agents["peers"].mcpServers == ["investiq"]
    assert agents["followup_router"].mcpServers == ["investiq"]


def test_load_agent_definitions_missing_dir(tmp_path: Path) -> None:
    """Returns empty dict when agents directory doesn't exist."""
    agents = load_agent_definitions(tmp_path / "nonexistent")
    assert agents == {}


# ---------------------------------------------------------------------------
# Event translation
# ---------------------------------------------------------------------------


def test_translate_text_event() -> None:
    """AssistantMessage with TextBlock yields TextEvent."""
    from claude_agent_sdk import AssistantMessage, TextBlock

    msg = AssistantMessage(content=[TextBlock(text="Hello world")], model="test")
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], TextEvent)
    assert events[0].text == "Hello world"


def test_translate_tool_use_event() -> None:
    """AssistantMessage with ToolUseBlock yields ToolUseEvent."""
    from claude_agent_sdk import AssistantMessage, ToolUseBlock

    msg = AssistantMessage(
        content=[ToolUseBlock(id="tu_1", name="fetch_financials", input={"entity_id": "IN-NSE:RELIANCE"})],
        model="test",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ToolUseEvent)
    assert events[0].tool_name == "fetch_financials"
    assert events[0].tool_use_id == "tu_1"


def test_translate_mixed_content() -> None:
    """Multiple content blocks in one message yield multiple events."""
    from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock

    msg = AssistantMessage(
        content=[
            TextBlock(text="Let me look that up."),
            ToolUseBlock(id="tu_2", name="lookup_company", input={"query": "TCS"}),
        ],
        model="test",
    )
    events = _translate_event(msg)

    assert len(events) == 2
    assert isinstance(events[0], TextEvent)
    assert isinstance(events[1], ToolUseEvent)


def test_translate_result_event() -> None:
    """ResultMessage yields ResultEvent."""
    from claude_agent_sdk import ResultMessage

    msg = ResultMessage(
        subtype="result",
        duration_ms=5000,
        duration_api_ms=4500,
        is_error=False,
        num_turns=3,
        session_id="sess-123",
        total_cost_usd=0.042,
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ResultEvent)
    assert events[0].session_id == "sess-123"
    assert events[0].cost_usd == 0.042
    assert events[0].num_turns == 3
    assert events[0].duration_ms == 5000


def test_translate_task_started() -> None:
    """TaskStartedMessage yields SubagentEvent with status='started'."""
    from claude_agent_sdk import TaskStartedMessage

    msg = TaskStartedMessage(
        subtype="task_started",
        data={},
        task_id="t1",
        description="Researching fundamentals",
        uuid="u1",
        session_id="s1",
        task_type="fundamentals",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], SubagentEvent)
    assert events[0].status == "started"
    assert events[0].agent_name == "fundamentals"


def test_translate_task_notification() -> None:
    """TaskNotificationMessage yields SubagentEvent with completion status."""
    from claude_agent_sdk import TaskNotificationMessage

    msg = TaskNotificationMessage(
        subtype="task_notification",
        data={},
        task_id="t2",
        status="completed",
        output_file="/tmp/out",
        summary="Fundamentals analysis complete",
        uuid="u2",
        session_id="s2",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], SubagentEvent)
    assert events[0].status == "completed"


def test_translate_unknown_message() -> None:
    """Unknown message types produce no events."""
    events = _translate_event("not a message")
    assert events == []


# ---------------------------------------------------------------------------
# System prompt building
# ---------------------------------------------------------------------------


def test_system_prompt_first_turn() -> None:
    """First turn prompt doesn't include follow-up instruction."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator.__new__(InvestIQOrchestrator)
    orch._orchestrator_prompt = "BASE PROMPT"

    prompt = orch._build_system_prompt(with_opinion=False, is_first_turn=True)

    assert "BASE PROMPT" in prompt
    assert "FOLLOW-UP TURN" not in prompt
    assert "OPINION MODE" not in prompt


def test_system_prompt_follow_up() -> None:
    """Follow-up turn appends follow-up instruction."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator.__new__(InvestIQOrchestrator)
    orch._orchestrator_prompt = "BASE PROMPT"

    prompt = orch._build_system_prompt(with_opinion=False, is_first_turn=False)

    assert "FOLLOW-UP TURN" in prompt
    assert "followup_router" in prompt


def test_system_prompt_with_opinion() -> None:
    """Opinion mode appends opinion instruction."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator.__new__(InvestIQOrchestrator)
    orch._orchestrator_prompt = "BASE PROMPT"

    prompt = orch._build_system_prompt(with_opinion=True, is_first_turn=True)

    assert "OPINION MODE" in prompt
    assert "opinion" in prompt.lower()


def test_system_prompt_opinion_plus_followup() -> None:
    """Both opinion and follow-up instructions can be active."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator.__new__(InvestIQOrchestrator)
    orch._orchestrator_prompt = "BASE PROMPT"

    prompt = orch._build_system_prompt(with_opinion=True, is_first_turn=False)

    assert "OPINION MODE" in prompt
    assert "FOLLOW-UP TURN" in prompt


# ---------------------------------------------------------------------------
# Conversation CRUD (SQLite integration)
# ---------------------------------------------------------------------------


async def test_start_conversation(tmp_path: Path) -> None:
    """start_conversation creates a row and returns a UUID."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation(entity_id="IN-NSE:RELIANCE")

    assert len(cid) == 36  # UUID format
    assert "-" in cid

    detail = await orch.get_conversation(cid)
    assert detail is not None
    assert detail.conversation_id == cid
    assert detail.entity_id == "IN-NSE:RELIANCE"
    assert detail.messages == []


async def test_list_conversations(tmp_path: Path) -> None:
    """list_conversations returns summaries ordered by recency."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid1 = await orch.start_conversation()
    cid2 = await orch.start_conversation(entity_id="US:TSLA")

    convos = await orch.list_conversations()
    assert len(convos) == 2
    assert all(isinstance(c, ConversationSummary) for c in convos)

    ids = {c.conversation_id for c in convos}
    assert cid1 in ids
    assert cid2 in ids


async def test_get_conversation_not_found(tmp_path: Path) -> None:
    """get_conversation returns None for unknown ID."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    detail = await orch.get_conversation("nonexistent-id")
    assert detail is None


# ---------------------------------------------------------------------------
# Conversation state persistence
# ---------------------------------------------------------------------------


async def test_persist_turn(tmp_path: Path) -> None:
    """_persist_turn appends messages and stores brief context."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    state = {
        "session_id": cid,
        "messages": [],
        "brief_context": "",
        "cached_tool_results": {},
    }

    wf = WorkflowState(stage="complete")
    await orch._persist_turn(cid, state, "Hello", "Brief output here", is_first_turn=True, wf=wf)

    detail = await orch.get_conversation(cid)
    assert detail is not None
    assert len(detail.messages) == 2
    assert detail.messages[0] == {"role": "user", "content": "Hello"}
    assert detail.messages[1] == {"role": "assistant", "content": "Brief output here"}
    assert detail.brief_context == "Brief output here"
    assert detail.workflow_state.stage == "complete"


async def test_persist_followup_keeps_brief(tmp_path: Path) -> None:
    """Follow-up turns don't overwrite the original brief_context."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    # First turn
    state = {"session_id": cid, "messages": [], "brief_context": "", "cached_tool_results": {}}
    wf = WorkflowState(stage="complete", final_brief="Full brief...")
    await orch._persist_turn(cid, state, "Analyze TCS", "Full brief...", is_first_turn=True, wf=wf)

    # Follow-up turn
    detail = await orch.get_conversation(cid)
    state2 = {
        "session_id": cid,
        "messages": detail.messages,
        "brief_context": detail.brief_context,
        "cached_tool_results": detail.cached_tool_results,
    }
    wf2 = WorkflowState(stage="followup")
    await orch._persist_turn(cid, state2, "What about margins?", "Margins are...", is_first_turn=False, wf=wf2)

    detail2 = await orch.get_conversation(cid)
    assert len(detail2.messages) == 4
    assert detail2.brief_context == "Full brief..."  # unchanged
    assert detail2.workflow_state.stage == "followup"


# ---------------------------------------------------------------------------
# send_user_message (mocked ClaudeSDKClient)
# ---------------------------------------------------------------------------


async def test_send_message_unknown_conversation(tmp_path: Path) -> None:
    """Yields ErrorEvent for unknown conversation_id."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")

    events = []
    async for ev in orch.send_user_message("nonexistent", "hello"):
        events.append(ev)

    assert len(events) == 1
    assert isinstance(events[0], ErrorEvent)
    assert events[0].is_fatal is True


async def test_send_message_streams_events(tmp_path: Path) -> None:
    """Full flow with mocked ClaudeSDKClient streams correct events."""
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    from agent.runtime import InvestIQOrchestrator

    # Build mock messages that ClaudeSDKClient.receive_response() will yield
    mock_messages = [
        AssistantMessage(content=[TextBlock(text="Analyzing RELIANCE...")], model="test"),
        AssistantMessage(content=[TextBlock(text=" Here are the results.")], model="test"),
        ResultMessage(
            subtype="result",
            duration_ms=2000,
            duration_api_ms=1800,
            is_error=False,
            num_turns=2,
            session_id="mock-sess",
            total_cost_usd=0.01,
        ),
    ]

    # Create a mock async iterator
    async def mock_receive():
        for m in mock_messages:
            yield m

    mock_client = AsyncMock()
    mock_client.query = AsyncMock()
    mock_client.receive_response = mock_receive
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    with patch("agent.runtime.ClaudeSDKClient", return_value=mock_client):
        events = []
        async for ev in orch.send_user_message(cid, "Analyze RELIANCE"):
            events.append(ev)

    # Should have 2 TextEvents + 1 ResultEvent
    text_events = [e for e in events if isinstance(e, TextEvent)]
    result_events = [e for e in events if isinstance(e, ResultEvent)]

    assert len(text_events) == 2
    assert text_events[0].text == "Analyzing RELIANCE..."
    assert text_events[1].text == " Here are the results."

    assert len(result_events) == 1
    assert result_events[0].cost_usd == 0.01

    # Verify state was persisted
    detail = await orch.get_conversation(cid)
    assert len(detail.messages) == 2
    assert detail.messages[0]["content"] == "Analyze RELIANCE"
    assert "Analyzing RELIANCE..." in detail.messages[1]["content"]
    assert detail.brief_context != ""


async def test_send_message_client_error(tmp_path: Path) -> None:
    """ClaudeSDKClient failure yields ErrorEvent then re-raises."""
    from agent.runtime import InvestIQOrchestrator

    mock_client = AsyncMock()
    mock_client.__aenter__ = AsyncMock(side_effect=ConnectionError("API down"))
    mock_client.__aexit__ = AsyncMock(return_value=False)

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    with patch("agent.runtime.ClaudeSDKClient", return_value=mock_client):
        events = []
        with pytest.raises(ConnectionError, match="API down"):
            async for ev in orch.send_user_message(cid, "test"):
                events.append(ev)

    assert any(isinstance(e, ErrorEvent) for e in events)
    error_event = next(e for e in events if isinstance(e, ErrorEvent))
    assert error_event.is_fatal is True
    assert "API down" in error_event.message


# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------


def test_build_options_first_turn(tmp_path: Path) -> None:
    """First turn sets session_id, not resume."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")

    opts = orch._build_options(
        conversation_id="conv-123",
        system_prompt="test prompt",
        is_first_turn=True,
    )

    assert opts.session_id == "conv-123"
    assert opts.resume is None
    assert opts.model == "claude-sonnet-4-5-20250514"
    assert "investiq" in opts.mcp_servers
    assert opts.permission_mode == "bypassPermissions"
    assert opts.can_use_tool is permission_check
    assert opts.agents is not None
    assert len(opts.agents) == 8


def test_build_options_follow_up(tmp_path: Path) -> None:
    """Follow-up turns set resume, not session_id."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")

    opts = orch._build_options(
        conversation_id="conv-456",
        system_prompt="test",
        is_first_turn=False,
    )

    assert opts.session_id is None
    assert opts.resume == "conv-456"


def test_build_options_hooks_wired(tmp_path: Path) -> None:
    """Hooks are correctly wired in options."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")

    opts = orch._build_options("c1", "prompt", is_first_turn=True)

    assert "PreToolUse" in opts.hooks
    assert "PostToolUse" in opts.hooks
    assert len(opts.hooks["PreToolUse"]) == 1
    assert len(opts.hooks["PostToolUse"]) == 1

    pre_hooks = opts.hooks["PreToolUse"][0].hooks
    post_hooks = opts.hooks["PostToolUse"][0].hooks
    assert log_tool_call_pre in pre_hooks
    assert log_tool_call_post in post_hooks


# ---------------------------------------------------------------------------
# ToolResultEvent translation
# ---------------------------------------------------------------------------


def test_translate_tool_result_in_assistant_message() -> None:
    """ToolResultBlock in AssistantMessage yields ToolResultEvent."""
    from claude_agent_sdk import AssistantMessage, ToolResultBlock

    msg = AssistantMessage(
        content=[ToolResultBlock(
            tool_use_id="tu_99",
            content="Financial data here",
            is_error=False,
        )],
        model="test",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ToolResultEvent)
    assert events[0].tool_use_id == "tu_99"
    assert events[0].content == "Financial data here"
    assert events[0].is_error is False


def test_translate_tool_result_error() -> None:
    """ToolResultBlock with is_error=True yields ToolResultEvent with is_error."""
    from claude_agent_sdk import AssistantMessage, ToolResultBlock

    msg = AssistantMessage(
        content=[ToolResultBlock(
            tool_use_id="tu_err",
            content="API timeout",
            is_error=True,
        )],
        model="test",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ToolResultEvent)
    assert events[0].is_error is True


def test_translate_tool_result_mcp_list_content() -> None:
    """ToolResultBlock with MCP-style list content is joined to text."""
    from claude_agent_sdk import AssistantMessage, ToolResultBlock

    msg = AssistantMessage(
        content=[ToolResultBlock(
            tool_use_id="tu_mcp",
            content=[
                {"type": "text", "text": "Part one."},
                {"type": "text", "text": "Part two."},
            ],
            is_error=False,
        )],
        model="test",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert events[0].content == "Part one. Part two."


def test_translate_user_message_tool_results() -> None:
    """UserMessage with ToolResultBlock content yields ToolResultEvent."""
    from claude_agent_sdk import ToolResultBlock, UserMessage

    msg = UserMessage(content=[
        ToolResultBlock(
            tool_use_id="tu_user",
            content="lookup result",
            is_error=False,
        ),
    ])
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ToolResultEvent)
    assert events[0].tool_use_id == "tu_user"
    assert events[0].content == "lookup result"


# ---------------------------------------------------------------------------
# WorkflowState tracking
# ---------------------------------------------------------------------------


def test_workflow_state_round_trip() -> None:
    """WorkflowState serialises to dict and back."""
    wf = WorkflowState(
        stage="research",
        intake_result={"horizon": "1yr"},
        lookup_result={"entity_id": "IN-NSE:TCS"},
        specialist_results={"fundamentals": "completed"},
        final_brief=None,
    )
    d = wf.to_dict()
    wf2 = WorkflowState.from_dict(d)

    assert wf2.stage == "research"
    assert wf2.intake_result == {"horizon": "1yr"}
    assert wf2.lookup_result == {"entity_id": "IN-NSE:TCS"}
    assert wf2.specialist_results == {"fundamentals": "completed"}
    assert wf2.final_brief is None


def test_workflow_state_from_empty_dict() -> None:
    """WorkflowState.from_dict({}) uses defaults."""
    wf = WorkflowState.from_dict({})
    assert wf.stage == "idle"
    assert wf.intake_result is None
    assert wf.specialist_results == {}


def test_update_workflow_started_event() -> None:
    """SubagentEvent with status='started' updates stage."""
    wf = WorkflowState(stage="idle")
    event = SubagentEvent(agent_name="intake", status="started")
    _update_workflow(wf, event)
    assert wf.stage == "intake"


def test_update_workflow_research_stage() -> None:
    """Multiple research subagents map to same 'research' stage."""
    wf = WorkflowState(stage="lookup")

    _update_workflow(wf, SubagentEvent(agent_name="fundamentals", status="started"))
    assert wf.stage == "research"

    _update_workflow(wf, SubagentEvent(agent_name="fundamentals", status="completed"))
    assert wf.specialist_results["fundamentals"] == "completed"

    _update_workflow(wf, SubagentEvent(agent_name="risks", status="started"))
    assert wf.stage == "research"  # Still research

    _update_workflow(wf, SubagentEvent(agent_name="risks", status="completed"))
    assert wf.specialist_results["risks"] == "completed"


def test_update_workflow_ignores_non_subagent_events() -> None:
    """Non-SubagentEvent events don't change workflow state."""
    wf = WorkflowState(stage="idle")
    _update_workflow(wf, TextEvent(text="hello"))
    assert wf.stage == "idle"

    _update_workflow(wf, ToolUseEvent(tool_name="x", tool_input={}, tool_use_id="1"))
    assert wf.stage == "idle"


def test_update_workflow_completed_records_status() -> None:
    """SubagentEvent with 'completed' or 'failed' stores result status."""
    wf = WorkflowState(stage="research")

    _update_workflow(wf, SubagentEvent(agent_name="peers", status="failed"))
    assert wf.specialist_results["peers"] == "failed"


# ---------------------------------------------------------------------------
# State persistence via state_json
# ---------------------------------------------------------------------------


async def test_state_json_persisted_on_turn(tmp_path: Path) -> None:
    """Workflow state is persisted to state_json on _persist_turn."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    state = {"session_id": cid, "messages": [], "brief_context": "", "cached_tool_results": {}}
    wf = WorkflowState(
        stage="complete",
        intake_result={"horizon": "3yr"},
        lookup_result={"entity_id": "IN-NSE:RELIANCE"},
        specialist_results={"fundamentals": "completed", "risks": "completed", "peers": "completed"},
        final_brief="# Research Brief\nReliance is...",
    )
    await orch._persist_turn(cid, state, "Analyze RELIANCE", "# Research Brief\nReliance is...", is_first_turn=True, wf=wf)

    detail = await orch.get_conversation(cid)
    assert detail.workflow_state.stage == "complete"
    assert detail.workflow_state.intake_result == {"horizon": "3yr"}
    assert detail.workflow_state.specialist_results["fundamentals"] == "completed"
    assert detail.workflow_state.final_brief == "# Research Brief\nReliance is..."


async def test_mid_stream_state_persist(tmp_path: Path) -> None:
    """_persist_state writes workflow state without touching messages."""
    from agent.runtime import InvestIQOrchestrator

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    wf = WorkflowState(stage="research")
    await orch._persist_state(cid, wf)

    detail = await orch.get_conversation(cid)
    assert detail.workflow_state.stage == "research"
    assert detail.messages == []  # Messages untouched


# ---------------------------------------------------------------------------
# ResultEvent stop_reason
# ---------------------------------------------------------------------------


def test_result_event_stop_reason() -> None:
    """ResultMessage with stop_reason populates ResultEvent.stop_reason."""
    from claude_agent_sdk import ResultMessage

    msg = ResultMessage(
        subtype="result",
        duration_ms=3000,
        duration_api_ms=2800,
        is_error=False,
        num_turns=5,
        session_id="sess-456",
        total_cost_usd=0.05,
        stop_reason="end_turn",
    )
    events = _translate_event(msg)

    assert len(events) == 1
    assert isinstance(events[0], ResultEvent)
    assert events[0].stop_reason == "end_turn"


# ---------------------------------------------------------------------------
# First turn vs follow-up: send_user_message sets correct stage
# ---------------------------------------------------------------------------


async def test_first_message_sets_intake_stage(tmp_path: Path) -> None:
    """First user message sets workflow stage to 'intake' and builds first-turn prompt."""
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    from agent.runtime import InvestIQOrchestrator

    mock_messages = [
        AssistantMessage(content=[TextBlock(text="Starting intake...")], model="test"),
        ResultMessage(
            subtype="result", duration_ms=1000, duration_api_ms=900,
            is_error=False, num_turns=1, session_id="s1", total_cost_usd=0.01,
        ),
    ]

    async def mock_receive():
        for m in mock_messages:
            yield m

    mock_client = AsyncMock()
    mock_client.query = AsyncMock()
    mock_client.receive_response = mock_receive
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    built_options = {}

    original_build = orch._build_options

    def capture_options(*args, **kwargs):
        opts = original_build(*args, **kwargs)
        built_options.update({
            "session_id": opts.session_id,
            "resume": opts.resume,
        })
        return opts

    with patch.object(orch, "_build_options", side_effect=capture_options), \
         patch("agent.runtime.ClaudeSDKClient", return_value=mock_client):
        events = []
        async for ev in orch.send_user_message(cid, "Analyze RELIANCE"):
            events.append(ev)

    # First turn uses session_id, not resume
    assert built_options["session_id"] == cid
    assert built_options["resume"] is None

    # Workflow state should be "complete" (first turn completes pipeline)
    detail = await orch.get_conversation(cid)
    assert detail.workflow_state.stage == "complete"


async def test_followup_uses_resume(tmp_path: Path) -> None:
    """Follow-up turn uses resume=conversation_id and follow-up prompt."""
    from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock

    from agent.runtime import InvestIQOrchestrator

    mock_messages = [
        AssistantMessage(content=[TextBlock(text="answer")], model="test"),
        ResultMessage(
            subtype="result", duration_ms=500, duration_api_ms=400,
            is_error=False, num_turns=1, session_id="s2", total_cost_usd=0.005,
        ),
    ]

    async def mock_receive():
        for m in mock_messages:
            yield m

    mock_client = AsyncMock()
    mock_client.query = AsyncMock()
    mock_client.receive_response = mock_receive
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=False)

    orch = InvestIQOrchestrator(db_path=tmp_path / "test.db")
    cid = await orch.start_conversation()

    # Simulate first turn already happened by inserting messages
    from storage.sqlite_db import SQLiteDB
    async with SQLiteDB(tmp_path / "test.db") as db:
        await db.update_conversation(cid, messages=[
            {"role": "user", "content": "Analyze TCS"},
            {"role": "assistant", "content": "Brief..."},
        ], brief_context="Brief...", state_json={"stage": "complete"})

    built_options = {}
    original_build = orch._build_options

    def capture_options(*args, **kwargs):
        opts = original_build(*args, **kwargs)
        built_options.update({
            "session_id": opts.session_id,
            "resume": opts.resume,
        })
        return opts

    with patch.object(orch, "_build_options", side_effect=capture_options), \
         patch("agent.runtime.ClaudeSDKClient", return_value=mock_client):
        events = []
        async for ev in orch.send_user_message(cid, "What about margins?"):
            events.append(ev)

    # Follow-up uses resume, not session_id
    assert built_options["session_id"] is None
    assert built_options["resume"] == cid
