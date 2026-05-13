"""Lookup node — resolves user input to a canonical ticker + jurisdiction.

Handles ambiguity (e.g., "Reliance" could be RELIANCE.NS or RELI.BO),
validates against known exchanges (NSE, BSE, NYSE, NASDAQ), and produces
a structured EntityID for downstream nodes.
Uses Sonnet 4.5.
"""

from __future__ import annotations
