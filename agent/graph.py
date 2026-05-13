"""LangGraph state machine defining the multi-agent research brief pipeline.

Flow:
  intake → lookup → planner → [fundamentals, risks, peers] (parallel) → synthesizer → opinion (optional)

Follow-up queries enter via followup_router.
"""

from __future__ import annotations
