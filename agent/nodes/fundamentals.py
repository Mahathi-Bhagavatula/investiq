"""Fundamentals node — gathers and analyzes financial fundamentals.

Pulls data from screener.in (India) or Yahoo Finance (US fallback):
revenue, margins, PE, PB, debt ratios, promoter holding, etc.
Produces a structured FundamentalsReport with confidence levels per metric.
Uses Sonnet 4.5 for tool-use.
"""

from __future__ import annotations
