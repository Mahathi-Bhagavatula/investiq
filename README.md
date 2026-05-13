# InvestIQ

Agentic investment-research copilot for Indian financial advisors. Ask about any Indian-listed company (or US ticker as fallback) and get a structured research brief with fundamentals, risks, peer comparison, and optional directional opinion.

## Architecture

Multi-agent pipeline built with **Claude Agent SDK + LangGraph**, backed by a custom in-process MCP server:

```
User query → Intake (clarifying Qs) → Lookup (resolve ticker)
  → Planner → [Fundamentals | Risks | Peers] (parallel)
  → Synthesizer → (optional) Opinion
  → Follow-up chat with cached context
```

**Stack:** Python 3.11+ · FastAPI · Next.js 14 · Milvus Lite · SQLite · Voyage embeddings

## Data sources

India-first: NSE/BSE filings, screener.in, MoneyControl. US fallback: SEC EDGAR, Yahoo Finance.

All scraped data is used for personal-project/educational purposes only. Rate limits and robots.txt are respected.

## Setup

```bash
uv sync
cp .env.example .env
# Fill in ANTHROPIC_API_KEY and VOYAGE_API_KEY
```

## Disclaimer

This is a portfolio/demonstration project. It is not a regulated investment product. No investment advice is provided. Opinion mode outputs are clearly marked as AI-generated directional views with explicit caveats.
