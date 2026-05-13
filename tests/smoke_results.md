# InvestIQ Smoke Test Results

**Run date:** 2026-05-12
**Status:** BLOCKED — API keys not configured
**Automated harness:** `tests/smoke_test.py` ready for execution

---

## Pre-flight Validation (No API Keys Required)

These checks confirm the infrastructure is wired correctly before running
the full agent pipeline.

### Entity Resolution

| Query | Result | Entity ID | Jurisdiction | Status |
|-------|--------|-----------|--------------|--------|
| RELIANCE | Reliance Industries Limited | IN-NSE:RELIANCE | IN-NSE | PASS |
| TCS | Tata Consultancy Services Limited | IN-NSE:TCS | IN-NSE | PASS |
| HDFCBANK | HDFC Bank Limited | IN-NSE:HDFCBANK | IN-NSE | PASS |
| NVDA | NVIDIA Corporation | US:NVDA | US | PASS |
| FAKECOMPANYXYZ | No match found | — | — | PASS (graceful) |

### Agent Definitions

| Agent | Model | MCP | Prompt (chars) | Status |
|-------|-------|-----|----------------|--------|
| intake | claude-sonnet-4-5-20250514 | none | 995 | PASS |
| lookup | claude-sonnet-4-5-20250514 | investiq | 650 | PASS |
| fundamentals | claude-sonnet-4-5-20250514 | investiq | 1273 | PASS |
| risks | claude-sonnet-4-5-20250514 | investiq | 1300 | PASS |
| peers | claude-sonnet-4-5-20250514 | investiq | 741 | PASS |
| synthesizer | claude-opus-4-5-20250805 | none | 1743 | PASS |
| opinion | claude-opus-4-5-20250805 | none | 1048 | PASS |
| followup_router | claude-sonnet-4-5-20250514 | investiq | 945 | PASS |

All 8 agents load successfully from `.claude/agents/*.md`.

### Orchestrator Lifecycle

| Check | Result |
|-------|--------|
| Create conversation | PASS — returns valid UUID |
| Get conversation | PASS — returns ConversationDetail with workflow_state |
| List conversations | PASS — returns ConversationSummary list |
| Build options (first turn) | PASS — session_id set, resume=None, 8 agents attached |
| Build options (follow-up) | PASS — session_id=None, resume set |
| System prompt (first turn) | PASS — no FOLLOW-UP marker |
| System prompt (follow-up) | PASS — includes FOLLOW-UP TURN instruction |
| System prompt (opinion mode) | PASS — includes OPINION MODE ACTIVE |
| WorkflowState round-trip | PASS — serialise/deserialise through SQLite |
| MCP server creation | PASS — returns SDK-compatible server dict |

### Hook Infrastructure

| Hook | Status |
|------|--------|
| log_tool_call_pre | PASS — logs to JSONL, checks cost budget |
| log_tool_call_post | PASS — computes latency, annotates failures |
| permission_check | PASS — tiered decisions, all logged |
| Cost budget enforcement | PASS — denies over-budget tools |

### Test Suite

- **311 tests passing** (0 failures, 1 deprecation warning from milvus-lite)
- Covers: chunker, embedder, milvus_client, pipeline, sqlite_db, hooks, runtime,
  lookup, screener, sec_edgar, yahoo_finance, transcripts, MCP tools

---

## Scenario Plan (Requires API Keys)

The automated harness at `tests/smoke_test.py` runs all 7 scenarios.

### Setup

```bash
# 1. Configure API keys
cp .env.example .env
# Edit .env with your ANTHROPIC_API_KEY and VOYAGE_API_KEY

# 2. Run all scenarios
.venv/bin/python tests/smoke_test.py

# 3. Run a single scenario
.venv/bin/python tests/smoke_test.py --scenario 1

# 4. Results are written to tests/smoke_results.md (this file gets overwritten)
```

### Scenario 1: Reliance Industries Brief

- **Query:** `brief on Reliance Industries, 3-5 year horizon, client advisory, client overweight banking`
- **Expected flow:** intake (may skip if context inline) → lookup → fundamentals + risks + peers (parallel) → synthesizer → brief
- **Spot-checks:** market cap, P/E, ROCE, risk section, peer section
- **Status:** PENDING

### Scenario 2: Follow-up — HDFC Bank Comparison

- **Query:** `How does this compare to HDFC Bank on profitability?`
- **Session:** follow-up on Scenario 1 conversation
- **Expected:** followup_router invokes peers or fundamentals for HDFCBANK
- **Spot-checks:** comparison is grounded in fetched numbers
- **Status:** PENDING

### Scenario 3: Follow-up — Horizon Change

- **Query:** `If I needed to exit in 18 months instead of 3 years, what would change?`
- **Session:** follow-up on Scenario 1 conversation
- **Expected:** followup_router answers from cached context, no fresh fetches
- **Spot-checks:** acknowledges original 3-5 year horizon
- **Status:** PENDING

### Scenario 4: TCS Brief

- **Query:** `brief on TCS, 1-3 year horizon, own portfolio, no constraints`
- **Expected:** full pipeline (new session)
- **Spot-checks:** rupee/currency risk, IT services demand mentioned
- **Status:** PENDING

### Scenario 5: HDFCBANK with Opinion

- **Query:** `brief on HDFCBANK with opinion`
- **Expected:** brief + opinion section with caveats
- **Spot-checks:** opinion section present, has caveats, no raw "BUY" signal
- **Status:** PENDING

### Scenario 6: NVDA (US Fallback)

- **Query:** `brief on NVDA, 3-5yr, own portfolio`
- **Expected:** US jurisdiction routing — SEC EDGAR + Yahoo + HF transcripts
- **Spot-checks:** mentions SEC/EDGAR, no screener.in references
- **Status:** PENDING

### Scenario 7: Unknown Company (Error Handling)

- **Query:** `brief on FAKECOMPANYXYZ`
- **Expected:** lookup fails gracefully, polite error, no crash
- **Spot-checks:** user gets clear message, no traceback
- **Status:** PENDING (pre-flight lookup test passed — graceful "No match found")

---

## Known Risk Areas

Based on code review, these are likely issues the smoke tests will surface:

| Risk | Severity | File | Detail |
|------|----------|------|--------|
| Subagent JSON output parsing | P0 | agent prompts | If subagents return free-form text instead of structured JSON, synthesizer may fail |
| Parallel specialist invocation | P1 | orchestrator.md | Depends on Claude correctly invoking 3 Task tools in one turn |
| Follow-up router re-fetching | P1 | followup_router.md | May re-invoke full pipeline instead of answering from context |
| Indian Cr formatting | P2 | synthesizer.md | Market cap may display as $ instead of ₹ Cr |
| Opinion guardrails | P1 | opinion.md | May produce "BUY" without sufficient caveats |
| Tool failure hallucination | P0 | hooks.py | PostToolUse hook annotates failures; verify agents respect annotation |
| Cost budget for filings | P1 | hooks.py | fetch_filings costs $0.05 — may hit $0.50 session budget |

---

## Blockers

1. **ANTHROPIC_API_KEY** — Not configured. Required for ClaudeSDKClient to run any agent session.
2. **VOYAGE_API_KEY** — Not configured. Required for `investiq ingest` if pre-ingestion is needed.
   - `search_corpus` tool returns empty results without ingested data.
   - The agent can still operate without corpus search (it has fetch_financials, fetch_peers, etc.).

### To unblock

```bash
cp .env.example .env
# Add your Anthropic API key (starts with sk-ant-)
# Add your Voyage API key (starts with vo-)

# Then run:
.venv/bin/python tests/smoke_test.py
```

The harness auto-loads `.env`, runs all 7 scenarios, and overwrites this file with full results.
