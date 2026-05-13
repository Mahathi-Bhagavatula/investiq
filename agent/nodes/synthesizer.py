"""Synthesizer node — combines outputs from fundamentals, risks, and peers into a brief.

Produces the final structured research brief with:
- Executive summary
- Fundamentals overview
- Risk assessment
- Peer comparison
- Data confidence section (what's solid, inferred, or missing)
- Source citations

Uses Opus 4.7 for high-quality synthesis.
"""

from __future__ import annotations
