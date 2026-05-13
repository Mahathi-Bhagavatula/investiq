"""Pydantic models for the evaluation harness.

Defines the golden set schema, judge verdicts, per-question results,
and the aggregated evaluation report.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel


# ---------------------------------------------------------------------------
# Golden set schema
# ---------------------------------------------------------------------------


class ExpectedAnswer(BaseModel, frozen=True):
    """What a correct answer should contain or satisfy."""

    answer_type: Literal[
        "numeric_range", "yes_no", "freeform_with_keywords", "freeform_qualitative"
    ]
    value_range: dict[str, Any] | None = None  # {min, max, unit}
    must_include_keywords: list[str] | None = None
    rubric: str | None = None
    must_cite_source: bool = False


class GoldenSetEntry(BaseModel, frozen=True):
    """A single golden Q&A pair for evaluation."""

    id: str
    entity_id: str
    question: str
    category: Literal["fundamentals", "risks", "peers", "factual_lookup", "edge_case"]
    expected: ExpectedAnswer
    difficulty: Literal["easy", "medium", "hard"]
    regression_critical: bool = False


# ---------------------------------------------------------------------------
# Tool trace
# ---------------------------------------------------------------------------


class ToolTraceEntry(BaseModel, frozen=True):
    """Record of a single tool invocation during an eval run."""

    tool_name: str
    tool_input: dict[str, Any]
    tool_use_id: str
    result_content: str
    is_error: bool = False


# ---------------------------------------------------------------------------
# Judge verdict
# ---------------------------------------------------------------------------


class JudgeVerdict(BaseModel, frozen=True):
    """Structured verdict from the LLM judge."""

    score: int  # 0-5
    passed: bool  # score >= 3
    reasoning: str
    violations: list[str] = []
    positive_signals: list[str] = []


# ---------------------------------------------------------------------------
# Per-question result
# ---------------------------------------------------------------------------


class QuestionResult(BaseModel, frozen=True):
    """Full result for a single evaluated question."""

    question_id: str
    entity_id: str
    question: str
    category: str
    difficulty: str
    regression_critical: bool
    final_answer: str
    tool_trace: list[ToolTraceEntry] = []
    latency_s: float = 0.0
    cost_usd: float = 0.0
    judge_verdict: JudgeVerdict | None = None
    conversation_id: str = ""
    error: str | None = None


# ---------------------------------------------------------------------------
# Aggregate stats
# ---------------------------------------------------------------------------


class CategoryStats(BaseModel, frozen=True):
    """Pass/fail breakdown for a question category."""

    category: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_score: float


class DifficultyStats(BaseModel, frozen=True):
    """Pass/fail breakdown for a difficulty level."""

    difficulty: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_score: float


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------


class EvalReport(BaseModel, frozen=True):
    """Aggregated evaluation report from a full run."""

    run_id: str
    run_timestamp: str
    total: int
    passed: int
    failed: int
    pass_rate: float
    by_category: list[CategoryStats] = []
    by_difficulty: list[DifficultyStats] = []
    avg_latency_s: float = 0.0
    total_cost_usd: float = 0.0
    per_question_results: list[QuestionResult] = []
    regression_critical_failures: list[str] = []  # question IDs
