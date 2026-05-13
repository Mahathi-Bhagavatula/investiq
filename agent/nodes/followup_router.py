"""FollowupRouter node — handles post-brief follow-up questions.

Routing logic:
1. Can the question be answered from cached brief data? -> Direct answer.
2. Does it need a specialist re-invocation? -> Route to the relevant node.
3. Does it need fresh data? -> Trigger targeted ingestion + specialist.

Uses Sonnet 4.5 for fast routing decisions.
"""

from __future__ import annotations
