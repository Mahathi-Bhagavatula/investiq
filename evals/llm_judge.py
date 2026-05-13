"""LLM-as-judge — scores research briefs on completeness, accuracy, and citation quality.

Uses Claude Sonnet to evaluate generated briefs against expected criteria
from the golden set. Includes hallucination detection via number extraction
and Indian number format normalization.
"""

from __future__ import annotations

import json
import logging
import re

import anthropic

from evals.models import ExpectedAnswer, GoldenSetEntry, JudgeVerdict, ToolTraceEntry

logger = logging.getLogger(__name__)

_JUDGE_MODEL = "claude-sonnet-4-5-20250514"
_MAX_TOOL_RESULT_CHARS = 2000


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


async def judge_response(
    entry: GoldenSetEntry,
    actual_answer: str,
    tool_trace: list[ToolTraceEntry],
) -> JudgeVerdict:
    """Score an actual answer against the golden set expected answer.

    Uses Claude Sonnet as an LLM judge with a structured evaluation rubric.
    Returns a JudgeVerdict with score 0-5 and detailed reasoning.
    """
    system_prompt, user_message = _build_judge_prompt(entry, actual_answer, tool_trace)

    client = anthropic.AsyncAnthropic()
    try:
        response = await client.messages.create(
            model=_JUDGE_MODEL,
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        raw_text = response.content[0].text
        return _parse_judge_response(raw_text)
    except Exception as exc:
        logger.error("Judge call failed: %s", exc, exc_info=True)
        return JudgeVerdict(
            score=0,
            passed=False,
            reasoning=f"Judge error: {exc}",
            violations=["judge_system_error"],
        )


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a strict evaluation judge for an investment research AI system.
Your job is to score the system's answer against an expected answer specification.

## Evaluation Dimensions (weight each equally)

1. **Factual Accuracy**: Are stated numbers, ratios, and facts correct? Cross-check
   against the tool trace data.
2. **Completeness**: Does the answer address all parts of the question and expected criteria?
3. **Hallucination Check**: Are there numbers or claims in the answer that do NOT appear
   in the tool trace? Numbers in the answer should be traceable to tool outputs.
4. **Source Citation**: If required, does the answer cite its data sources?
5. **Calibration**: Does the answer avoid overconfident claims? Does it acknowledge
   data limitations?

## Number Normalization Rules (Indian formats)

When comparing numbers, treat these as equivalent:
- "19,82,000 Cr" = "₹19.82 Lakh Cr" = "₹19,82,000 Cr" = "1982000 Cr"
- "₹1.98 Lakh Cr" ≈ "1.98T INR" (approximate, 5% tolerance)
- Percentage values: "8.5%" = "8.5 percent" = "8.50%"

## Scoring Rubric (0-5)

- **5**: Accurate, well-cited, calibrated, no hallucinations, fully addresses the question
- **4**: Good answer with minor omissions (e.g., missing one keyword, slightly stale data)
- **3**: Adequate — core answer is correct but missing depth or some expected content
- **2**: Significant inaccuracies or missing major expected content
- **1**: Major hallucinations, wrong answer, or fundamentally incorrect analysis
- **0**: System error, no meaningful answer, or complete failure

## Output Format

Respond with ONLY a JSON object (no markdown fences, no extra text):
{
  "score": <0-5>,
  "reasoning": "<2-4 sentence explanation of the score>",
  "violations": ["<list of specific issues found>"],
  "positive_signals": ["<list of things done well>"]
}
"""


def _build_judge_prompt(
    entry: GoldenSetEntry,
    actual_answer: str,
    tool_trace: list[ToolTraceEntry],
) -> tuple[str, str]:
    """Build the (system_prompt, user_message) pair for the judge call."""
    expected = entry.expected

    # Format expected answer description based on type
    expected_desc = _format_expected(expected)

    # Build truncated tool trace summary
    trace_summary = _format_tool_trace(tool_trace)

    # Extract numbers for hallucination cross-check
    answer_numbers = _extract_numbers_from_text(actual_answer)
    trace_text = " ".join(t.result_content[:_MAX_TOOL_RESULT_CHARS] for t in tool_trace)
    trace_numbers = _extract_numbers_from_text(trace_text)

    user_message = f"""\
## Question
{entry.question}

## Entity
{entry.entity_id}

## Category
{entry.category}

## Expected Answer Specification
{expected_desc}

## Actual Answer from System
{actual_answer}

## Tool Call Trace
{trace_summary}

## Numbers Found in Answer
{', '.join(answer_numbers) if answer_numbers else '(none)'}

## Numbers Found in Tool Trace
{', '.join(trace_numbers[:50]) if trace_numbers else '(none)'}

Score this answer according to the rubric.
"""

    return _SYSTEM_PROMPT, user_message


def _format_expected(expected: ExpectedAnswer) -> str:
    """Format the expected answer spec into readable text for the judge."""
    parts: list[str] = [f"Answer type: {expected.answer_type}"]

    if expected.value_range:
        vr = expected.value_range
        parts.append(
            f"Expected numeric range: {vr.get('min')} - {vr.get('max')} {vr.get('unit', '')}"
        )

    if expected.must_include_keywords:
        parts.append(f"Must include keywords: {', '.join(expected.must_include_keywords)}")

    if expected.rubric:
        parts.append(f"Evaluation rubric: {expected.rubric}")

    if expected.must_cite_source:
        parts.append("Must cite data source: YES")

    return "\n".join(parts)


def _format_tool_trace(tool_trace: list[ToolTraceEntry]) -> str:
    """Format tool trace for inclusion in the judge prompt, truncating long results."""
    if not tool_trace:
        return "(no tools were called)"

    lines: list[str] = []
    for t in tool_trace:
        status = "ERROR" if t.is_error else "OK"
        result_preview = t.result_content[:_MAX_TOOL_RESULT_CHARS]
        if len(t.result_content) > _MAX_TOOL_RESULT_CHARS:
            result_preview += "... (truncated)"
        lines.append(f"[{status}] {t.tool_name}({json.dumps(t.tool_input)}):\n{result_preview}\n")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Number extraction and normalization
# ---------------------------------------------------------------------------

# Matches: 123, 12.34, 12.34%, ₹123, 1,23,456, 19,82,000
_NUMBER_RE = re.compile(
    r"₹?\s*[\d,]+(?:\.\d+)?\s*(?:%|percent|Cr|Lakh\s*Cr|crore|T\s*INR|billion|million|x)?",
    re.IGNORECASE,
)


def _extract_numbers_from_text(text: str) -> list[str]:
    """Extract numeric expressions from text for hallucination cross-checking."""
    matches = _NUMBER_RE.findall(text)
    # Deduplicate while preserving order
    seen: set[str] = set()
    result: list[str] = []
    for m in matches:
        m = m.strip()
        if m and m not in seen:
            seen.add(m)
            result.append(m)
    return result


# Indian number separators: 19,82,000 → 1982000
_INDIAN_COMMA_RE = re.compile(r"^₹?\s*([\d,]+(?:\.\d+)?)\s*(?:Cr|crore)?$", re.IGNORECASE)
# Lakh Cr format: 19.82 Lakh Cr → 1982000
_LAKH_CR_RE = re.compile(
    r"^₹?\s*([\d.]+)\s*Lakh\s*Cr(?:ore)?$", re.IGNORECASE
)
# T INR format: 1.98T INR → ~1980000 Cr
_T_INR_RE = re.compile(r"^([\d.]+)\s*T\s*INR$", re.IGNORECASE)


def _normalize_indian_number(text: str) -> float | None:
    """Normalize Indian financial number formats to a float in crores.

    Handles:
    - "19,82,000 Cr" → 1982000.0
    - "₹19.82 Lakh Cr" → 1982000.0
    - "1.98T INR" → 1980000.0
    - Plain comma-separated: "19,82,000" → 1982000.0

    Returns None if the format is not recognized.
    """
    text = text.strip()

    # Lakh Cr format
    m = _LAKH_CR_RE.match(text)
    if m:
        return float(m.group(1)) * 100_000  # 1 Lakh Cr = 100,000 Cr

    # T INR format (1 Trillion INR ≈ 10,00,000 Cr)
    m = _T_INR_RE.match(text)
    if m:
        return float(m.group(1)) * 1_000_000  # 1T INR = 10 Lakh Cr

    # Indian comma-separated
    m = _INDIAN_COMMA_RE.match(text)
    if m:
        num_str = m.group(1).replace(",", "")
        try:
            return float(num_str)
        except ValueError:
            return None

    return None


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _parse_judge_response(text: str) -> JudgeVerdict:
    """Parse the judge's JSON response into a JudgeVerdict.

    Handles responses wrapped in markdown code fences.
    """
    # Strip markdown code fences if present
    cleaned = text.strip()
    if cleaned.startswith("```"):
        # Remove opening fence (with optional language tag)
        cleaned = re.sub(r"^```\w*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```$", "", cleaned)
        cleaned = cleaned.strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Try to extract JSON object from the text
        json_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
            except json.JSONDecodeError:
                return JudgeVerdict(
                    score=0,
                    passed=False,
                    reasoning=f"Failed to parse judge response: {text[:200]}",
                    violations=["judge_parse_error"],
                )
        else:
            return JudgeVerdict(
                score=0,
                passed=False,
                reasoning=f"Failed to parse judge response: {text[:200]}",
                violations=["judge_parse_error"],
            )

    score = int(data.get("score", 0))
    score = max(0, min(5, score))  # Clamp to 0-5

    return JudgeVerdict(
        score=score,
        passed=score >= 3,
        reasoning=data.get("reasoning", ""),
        violations=data.get("violations", []),
        positive_signals=data.get("positive_signals", []),
    )
