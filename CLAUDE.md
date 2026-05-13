# InvestIQ — Agent Instructions (CLAUDE.md)

## Project context
InvestIQ is a multi-agent research-synthesis platform for Indian financial advisors. Given any Indian-listed (or US fallback) company, it produces a structured research brief covering fundamentals, risks, peer comparison, and optional opinion mode. Follow-up Q&A is supported via persistent agent sessions.

Target audience for code review: a senior recruiter or staff engineer clicking the GitHub repo. The goal is to demonstrate production agentic AI patterns, not to ship a real regulated investment product.

## Engineering preferences
- Python 3.11+, full type hints. Pydantic for any data crossing module boundaries.
- Async by default in I/O code (ingestion, agent runtime, FastAPI). Sync is fine for pure computation.
- Use uv for dependency management.
- Functions under 50 lines. Single responsibility.
- No bare except. Catch specific exceptions; re-raise or log with context.
- Test pyramid: heavy on eval harness, light on unit tests. Portfolio project, not a 5-year codebase.

## Architectural decisions (do not deviate without asking)
- LLM: Anthropic Claude. Opus 4.5 for synthesizer + opinion. Sonnet 4.5 for tool-use agents (fundamentals/risks/peers/intake/lookup/followup_router).
- Embeddings: Voyage voyage-3-large (1024 dim).
- Vector store: Milvus Lite, embedded, single file at data/milvus.db.
- Structured DB: SQLite via aiosqlite. Migrations are CREATE TABLE IF NOT EXISTS on startup + incremental ALTER TABLE for new columns (state_json, deleted_at).
- Agent orchestration: LangGraph state machine wrapping the Claude Agent SDK ClaudeSDKClient.
- MCP: custom in-process MCP server (create_sdk_mcp_server pattern). Tools are jurisdiction-aware — they route to India or US data sources based on the resolved entity_id.
- API: FastAPI with SSE streaming (sse-starlette). All routes under /api prefix. Conversations are the primary abstraction (create → message via SSE → get/list/delete). Frontend: Next.js 14 + Tailwind + shadcn/ui. shadcn components installed on-demand.
- Deployment target: Cloud Run (backend) + Vercel (frontend); local-first for development.

## Data layer principles
- HTTP caching at the boundary: every external request goes through ingestion/cache.py with disk-backed cache + TTL.
- Respect robots.txt. Rate-limit aggressively (0.5-1s between requests per source). Identify the bot honestly in User-Agent.
- Scraped data is for personal-project use only — README must document this.
- Three jurisdictions to handle: IN-NSE, IN-BSE (often the same company on both), US.
- Failed fetches degrade gracefully — agent gets `data_unavailable: true` rather than an exception bubbling up.

## Interactive / conversational design
- Use ClaudeSDKClient (not query()) for the agent runtime — persistent sessions across turns.
- LangGraph manages the multi-agent flow within a single "generate brief" turn.
- For follow-up Q&A, the FollowupRouter node decides: answer from cached state, re-invoke a specialist, or fetch new data.
- Session state persists in SQLite "conversations" table; full message history + brief context + cached tool results.

## Output framing (responsible AI)
- Default mode: research brief with confidence levels per claim. No buy/sell call.
- Opinion mode (opt-in via --with-opinion flag or UI toggle): directional view with explicit caveats and limitations.
- Every claim cites its source. Sources are URLs or local document IDs.
- "Data confidence" section at the end of every brief: what's high-quality data, what's inferred, what's missing.

## Style
- Prose over emojis in comments.
- README-driven: every major module gets a short README.md explaining what it does.
- When making architectural decisions not specified here, ask the user.

## What NOT to build
- No authentication, no multi-user. Single-user local app.
- No real-time market data (prices update no more than once per session start).
- No trading signals. No "BUY/SELL" without explicit opinion-mode opt-in.
- No paid data sources. Free / scraped / Yahoo Finance only.
