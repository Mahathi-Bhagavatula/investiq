"""Evaluation harness — golden set tests and LLM-as-judge scoring."""

from evals.models import (
    CategoryStats,
    DifficultyStats,
    EvalReport,
    ExpectedAnswer,
    GoldenSetEntry,
    JudgeVerdict,
    QuestionResult,
    ToolTraceEntry,
)
from evals.llm_judge import judge_response
from evals.report_html import generate_html_report
from evals.runner import run_evals

__all__ = [
    "CategoryStats",
    "DifficultyStats",
    "EvalReport",
    "ExpectedAnswer",
    "GoldenSetEntry",
    "JudgeVerdict",
    "QuestionResult",
    "ToolTraceEntry",
    "generate_html_report",
    "judge_response",
    "run_evals",
]
