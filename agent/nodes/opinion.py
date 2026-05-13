"""Opinion node — optional directional view on the company.

Only invoked when explicitly requested (--with-opinion flag or UI toggle).
Produces a clearly-caveated directional assessment with:
- Bull case / bear case
- Key catalysts and risks
- Explicit limitations and disclaimers

Uses Opus 4.7 for nuanced reasoning.
"""

from __future__ import annotations
