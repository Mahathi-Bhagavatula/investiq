"""Risks node — identifies and categorizes risk factors.

Sources: recent news (MoneyControl), regulatory filings (NSE/BSE or SEC),
earnings call transcripts, and sector-level risks.
Produces a RiskReport with severity ratings and source citations.
Uses Sonnet 4.5 for tool-use.
"""

from __future__ import annotations
