"""HTML report generator for evaluation runs.

Produces a self-contained HTML file with Chart.js visualizations,
summary tables, and expandable per-question details.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

from evals.models import EvalReport, QuestionResult

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_OUTPUT = _PROJECT_ROOT / "evals" / "reports" / "latest.html"


def generate_html_report(
    report: EvalReport,
    output_path: Path | None = None,
) -> Path:
    """Generate a self-contained HTML report with Chart.js charts.

    Returns the path to the generated HTML file.
    """
    if output_path is None:
        output_path = _DEFAULT_OUTPUT

    output_path.parent.mkdir(parents=True, exist_ok=True)

    content = _build_html(report)
    output_path.write_text(content)
    return output_path


# ---------------------------------------------------------------------------
# HTML construction
# ---------------------------------------------------------------------------


def _build_html(report: EvalReport) -> str:
    """Assemble the full HTML document."""
    regression_banner = ""
    if report.regression_critical_failures:
        fail_list = "".join(
            f"<li><code>{_esc(qid)}</code></li>"
            for qid in report.regression_critical_failures
        )
        regression_banner = f"""
        <div class="alert alert-regression">
            <strong>Regression Failures ({len(report.regression_critical_failures)})</strong>
            <ul>{fail_list}</ul>
        </div>
        """

    category_chart_data = _build_category_chart_data(report)
    category_table = _build_category_table(report)
    difficulty_table = _build_difficulty_table(report)
    question_rows = _build_question_rows(report)

    return f"""\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>InvestIQ Eval Report — {_esc(report.run_id)}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         background: #f5f5f5; color: #333; line-height: 1.6; padding: 2rem; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  h1 {{ font-size: 1.8rem; margin-bottom: 0.5rem; }}
  h2 {{ font-size: 1.3rem; margin: 1.5rem 0 0.75rem; color: #555; }}

  .header {{ background: #fff; border-radius: 8px; padding: 1.5rem 2rem;
             box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }}
  .header-stats {{ display: flex; gap: 2rem; flex-wrap: wrap; margin-top: 1rem; }}
  .stat {{ text-align: center; }}
  .stat-value {{ font-size: 2.5rem; font-weight: 700; }}
  .stat-value.pass {{ color: #16a34a; }}
  .stat-value.fail {{ color: #dc2626; }}
  .stat-label {{ font-size: 0.85rem; color: #888; text-transform: uppercase; }}

  .alert {{ border-radius: 8px; padding: 1rem 1.5rem; margin-bottom: 1.5rem; }}
  .alert-regression {{ background: #fef2f2; border: 1px solid #fca5a5; color: #991b1b; }}
  .alert-regression ul {{ margin: 0.5rem 0 0 1.5rem; }}

  .card {{ background: #fff; border-radius: 8px; padding: 1.5rem;
           box-shadow: 0 1px 3px rgba(0,0,0,0.1); margin-bottom: 1.5rem; }}

  .chart-container {{ max-width: 700px; margin: 0 auto; }}

  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid #e5e7eb; }}
  th {{ background: #f9fafb; font-weight: 600; color: #555; }}
  tr:hover {{ background: #f9fafb; }}

  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px;
            font-size: 0.8rem; font-weight: 600; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fef2f2; color: #991b1b; }}
  .badge-critical {{ background: #fef9c3; color: #854d0e; }}

  details {{ margin: 0.5rem 0; }}
  details summary {{ cursor: pointer; font-weight: 500; padding: 0.25rem 0; }}
  details .detail-content {{ background: #f9fafb; border-radius: 4px;
                              padding: 1rem; margin-top: 0.5rem; font-size: 0.85rem; }}
  .tool-trace {{ font-family: monospace; white-space: pre-wrap; word-break: break-all;
                 background: #1e293b; color: #e2e8f0; padding: 0.75rem;
                 border-radius: 4px; max-height: 300px; overflow-y: auto; }}
  .answer-text {{ white-space: pre-wrap; max-height: 400px; overflow-y: auto;
                  padding: 0.75rem; background: #f0fdf4; border-radius: 4px; }}
  .violations {{ color: #dc2626; }}
  .positives {{ color: #16a34a; }}

  footer {{ text-align: center; color: #aaa; font-size: 0.8rem; margin-top: 2rem; }}
</style>
</head>
<body>
<div class="container">

  <!-- Header -->
  <div class="header">
    <h1>InvestIQ Evaluation Report</h1>
    <p style="color: #888;">Run {_esc(report.run_id)} &mdash; {_esc(report.run_timestamp[:19])}</p>
    <div class="header-stats">
      <div class="stat">
        <div class="stat-value {'pass' if report.pass_rate >= 0.7 else 'fail'}">{report.pass_rate:.0%}</div>
        <div class="stat-label">Pass Rate</div>
      </div>
      <div class="stat">
        <div class="stat-value">{report.passed}/{report.total}</div>
        <div class="stat-label">Passed / Total</div>
      </div>
      <div class="stat">
        <div class="stat-value">{report.avg_latency_s:.1f}s</div>
        <div class="stat-label">Avg Latency</div>
      </div>
      <div class="stat">
        <div class="stat-value">${report.total_cost_usd:.4f}</div>
        <div class="stat-label">Total Cost</div>
      </div>
    </div>
  </div>

  {regression_banner}

  <!-- Category Chart -->
  <div class="card">
    <h2>Results by Category</h2>
    <div class="chart-container">
      <canvas id="categoryChart"></canvas>
    </div>
  </div>

  <!-- Category Table -->
  <div class="card">
    <h2>Category Breakdown</h2>
    {category_table}
  </div>

  <!-- Difficulty Table -->
  <div class="card">
    <h2>Difficulty Breakdown</h2>
    {difficulty_table}
  </div>

  <!-- Per-Question Results -->
  <div class="card">
    <h2>Per-Question Results</h2>
    <table>
      <thead>
        <tr>
          <th>ID</th>
          <th>Entity</th>
          <th>Category</th>
          <th>Difficulty</th>
          <th>Score</th>
          <th>Result</th>
          <th>Latency</th>
          <th>Reasoning</th>
        </tr>
      </thead>
      <tbody>
        {question_rows}
      </tbody>
    </table>
  </div>

</div>

<footer>Generated by InvestIQ Evaluation Harness</footer>

<script>
{category_chart_data}
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# Chart data
# ---------------------------------------------------------------------------


def _build_category_chart_data(report: EvalReport) -> str:
    """Build the Chart.js JavaScript for the category bar chart."""
    labels = [c.category for c in report.by_category]
    passed = [c.passed for c in report.by_category]
    failed = [c.failed for c in report.by_category]

    return f"""\
const ctx = document.getElementById('categoryChart').getContext('2d');
new Chart(ctx, {{
  type: 'bar',
  data: {{
    labels: {json.dumps(labels)},
    datasets: [
      {{
        label: 'Passed',
        data: {json.dumps(passed)},
        backgroundColor: 'rgba(22, 163, 74, 0.7)',
        borderColor: 'rgba(22, 163, 74, 1)',
        borderWidth: 1
      }},
      {{
        label: 'Failed',
        data: {json.dumps(failed)},
        backgroundColor: 'rgba(220, 38, 38, 0.7)',
        borderColor: 'rgba(220, 38, 38, 1)',
        borderWidth: 1
      }}
    ]
  }},
  options: {{
    responsive: true,
    plugins: {{
      legend: {{ position: 'top' }},
    }},
    scales: {{
      x: {{ stacked: true }},
      y: {{ stacked: true, beginAtZero: true, ticks: {{ stepSize: 1 }} }}
    }}
  }}
}});
"""


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _build_category_table(report: EvalReport) -> str:
    """Build the HTML category summary table."""
    rows = ""
    for c in report.by_category:
        rows += f"""\
        <tr>
          <td>{_esc(c.category)}</td>
          <td>{c.total}</td>
          <td>{c.passed}</td>
          <td>{c.failed}</td>
          <td>{c.pass_rate:.0%}</td>
          <td>{c.avg_score:.1f}</td>
        </tr>
"""
    return f"""\
    <table>
      <thead>
        <tr><th>Category</th><th>Total</th><th>Passed</th><th>Failed</th><th>Pass Rate</th><th>Avg Score</th></tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
"""


def _build_difficulty_table(report: EvalReport) -> str:
    """Build the HTML difficulty summary table."""
    rows = ""
    for d in report.by_difficulty:
        rows += f"""\
        <tr>
          <td>{_esc(d.difficulty)}</td>
          <td>{d.total}</td>
          <td>{d.passed}</td>
          <td>{d.failed}</td>
          <td>{d.pass_rate:.0%}</td>
          <td>{d.avg_score:.1f}</td>
        </tr>
"""
    return f"""\
    <table>
      <thead>
        <tr><th>Difficulty</th><th>Total</th><th>Passed</th><th>Failed</th><th>Pass Rate</th><th>Avg Score</th></tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
"""


# ---------------------------------------------------------------------------
# Per-question rows with expandable details
# ---------------------------------------------------------------------------


def _build_question_rows(report: EvalReport) -> str:
    """Build per-question table rows with expandable detail sections."""
    rows = ""
    for r in report.per_question_results:
        verdict = r.judge_verdict
        score = verdict.score if verdict else 0
        passed = verdict.passed if verdict else False
        reasoning = verdict.reasoning if verdict else (r.error or "No verdict")

        badge_cls = "badge-pass" if passed else "badge-fail"
        badge_text = "PASS" if passed else "FAIL"
        critical_badge = ' <span class="badge badge-critical">critical</span>' if r.regression_critical else ""

        # Expandable details
        detail = _build_question_detail(r)

        rows += f"""\
        <tr>
          <td><code>{_esc(r.question_id)}</code>{critical_badge}</td>
          <td>{_esc(r.entity_id)}</td>
          <td>{_esc(r.category)}</td>
          <td>{_esc(r.difficulty)}</td>
          <td>{score}/5</td>
          <td><span class="badge {badge_cls}">{badge_text}</span></td>
          <td>{r.latency_s:.1f}s</td>
          <td style="max-width:300px;font-size:0.8rem;">{_esc(reasoning[:150])}</td>
        </tr>
        <tr>
          <td colspan="8" style="padding:0;">{detail}</td>
        </tr>
"""
    return rows


def _build_question_detail(r: QuestionResult) -> str:
    """Build the expandable detail section for a question result."""
    verdict = r.judge_verdict

    violations_html = ""
    if verdict and verdict.violations:
        items = "".join(f"<li>{_esc(v)}</li>" for v in verdict.violations)
        violations_html = f'<p class="violations"><strong>Violations:</strong></p><ul class="violations">{items}</ul>'

    positives_html = ""
    if verdict and verdict.positive_signals:
        items = "".join(f"<li>{_esc(s)}</li>" for s in verdict.positive_signals)
        positives_html = f'<p class="positives"><strong>Positive Signals:</strong></p><ul class="positives">{items}</ul>'

    # Tool trace
    trace_lines: list[str] = []
    for t in r.tool_trace:
        status = "ERR" if t.is_error else "OK"
        preview = t.result_content[:500]
        trace_lines.append(f"[{status}] {t.tool_name}({json.dumps(t.tool_input)})\n  → {preview}")
    trace_text = "\n\n".join(trace_lines) if trace_lines else "(no tools called)"

    answer_preview = r.final_answer[:2000] if r.final_answer else "(no answer)"

    return f"""\
    <details>
      <summary>View details for {_esc(r.question_id)}</summary>
      <div class="detail-content">
        <p><strong>Question:</strong> {_esc(r.question)}</p>
        {violations_html}
        {positives_html}
        <p><strong>Answer:</strong></p>
        <div class="answer-text">{_esc(answer_preview)}</div>
        <p style="margin-top:0.75rem;"><strong>Tool Trace ({len(r.tool_trace)} calls):</strong></p>
        <div class="tool-trace">{_esc(trace_text)}</div>
      </div>
    </details>
"""


def _esc(text: str) -> str:
    """HTML-escape a string."""
    return html.escape(str(text))
