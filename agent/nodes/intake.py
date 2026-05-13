"""Intake node — asks 2-3 clarifying questions about the user's research request.

Gathers: investment horizon, purpose (due diligence / portfolio review / idea screening),
and any constraints (sector exclusions, ESG preferences, etc.).
Uses Sonnet 4.5 for fast tool-use interaction.
"""

from __future__ import annotations
