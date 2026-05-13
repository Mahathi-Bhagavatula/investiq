"""Planner node — determines which specialist agents to invoke and their priorities.

Based on the user's stated purpose and constraints, the planner decides:
- Which data sources to query (and in what order)
- Whether opinion mode is requested
- Any sector-specific analysis templates to apply
"""

from __future__ import annotations
