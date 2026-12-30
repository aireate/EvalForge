"""Rich console, Markdown PR summary, and standalone HTML report generators."""

from __future__ import annotations

import html
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from evalforge.core.models import EvalRunReport


def render_console_report(report: EvalRunReport, console: Console | None = None) -> None:
    out = console or Console()
    summary = (
        f"[bold]Run ID:[/bold] {report.run_id}   "
        f"[bold]Name:[/bold] {report.run_name}   "
        f"[bold]Agent:[/bold] {report.agent_version}\n"
        f"[bold]Passed:[/bold] {report.passed_cases}/{report.total_cases} "
        f"([bold cyan]{report.pass_rate * 100:.1f}%[/bold cyan])"
    )
    out.print(Panel(summary, title="EvalForge Agent Evaluation Report", expand=False))

    table = Table(show_header=True, header_style="bold magenta")
    table.add_column("Task ID", style="dim")
    table.add_column("Status")
    table.add_column("Steps", justify="right")
    table.add_column("Latency (ms)", justify="right")
    table.add_column("Metric Breakdown")

    for case in report.results:
        badge = "[green]PASS[/green]" if case.passed else "[red]FAIL[/red]"
        metrics_str = ", ".join(f"{m.metric_name}={m.score:.2f}({'OK' if m.passed else 'X'})" for m in case.metrics)
        table.add_row(
            case.task.name or case.task.task_id,
            badge,
            str(case.trace.step_count),
            f"{case.trace.duration_ms:.1f}",
            metrics_str,
        )
    out.print(table)

    if report.reliability:
        rel_table = Table(title="Reliability (pass@k & pass^k)", header_style="bold yellow")
        rel_table.add_column("Task ID")
        rel_table.add_column("Trials", justify="right")
        rel_table.add_column("Successes", justify="right")
        rel_table.add_column("k", justify="right")
        rel_table.add_column("pass@k", justify="right")
        rel_table.add_column("pass^k", justify="right")
        for rel in report.reliability:
            rel_table.add_row(
                rel.task_id,
                str(rel.trials),
                str(rel.successes),
                str(rel.k),
                f"{rel.pass_at_k:.3f}",
                f"{rel.pass_hat_k:.3f}",
            )
        out.print(rel_table)


def export_markdown_summary(report: EvalRunReport) -> str:
    lines = [
        f"## EvalForge Report: `{report.run_name}` (`{report.run_id}`)",
        "",
        f"- **Agent Version**: `{report.agent_version}`",
        f"- **Pass Rate**: **{report.passed_cases}/{report.total_cases} ({report.pass_rate * 100:.1f}%)**",
        "",
        "| Task | Status | Steps | Metrics |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for case in report.results:
        status = "PASS" if case.passed else "FAIL"
        m_summary = "; ".join(f"`{m.metric_name}`: {m.score:.2f}" for m in case.metrics)
        lines.append(f"| {case.task.name or case.task.task_id} | {status} | {case.trace.step_count} | {m_summary} |")
    return "\n".join(lines) + "\n"


def export_html_report(report: EvalRunReport, output_path: str | Path) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    rows_html: list[str] = []
    for case in report.results:
        badge_cls = "pass" if case.passed else "fail"
        badge_txt = "PASS" if case.passed else "FAIL"
        metrics_li = "".join(
            f"<li><strong>{html.escape(m.metric_name)}</strong>: {m.score:.2f} "
            f"({'PASS' if m.passed else 'FAIL'}) — {html.escape(m.reason)}</li>"
            for m in case.metrics
        )
        tools_li = "".join(
            f"<li><code>{html.escape(tc.tool_name)}({html.escape(str(tc.arguments))})</code> "
            f"&rarr; <code>{html.escape(str(tc.output))}</code></li>"
            for tc in case.trace.tool_calls
        )
        rows_html.append(
            f"""
            <div class="card">
              <h3>{html.escape(case.task.name or case.task.task_id)}
                  <span class="badge {badge_cls}">{badge_txt}</span></h3>
              <p><strong>Prompt:</strong> {html.escape(case.task.input_prompt)}</p>
              <p><strong>Final Output:</strong> {html.escape(case.trace.final_output)}</p>
              <details><summary>Tool Trajectory ({len(case.trace.tool_calls)} calls)</summary>
                <ol>{tools_li or "<li>No tool calls</li>"}</ol>
              </details>
              <ul>{metrics_li}</ul>
            </div>
            """
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>EvalForge Report - {html.escape(report.run_name)}</title>
  <style>
    body {{ font-family: system-ui, sans-serif; margin: 2rem auto;
      max-width: 960px; color: #1e293b; background: #f8fafc; }}
    .header {{ background: #0f172a; color: #f8fafc; padding: 1.5rem; border-radius: 10px; margin-bottom: 1.5rem; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0;
      border-radius: 8px; padding: 1.25rem; margin-bottom: 1rem; }}
    .badge {{ padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem; margin-left: 0.5rem; }}
    .pass {{ background: #dcfce7; color: #166534; }}
    .fail {{ background: #fee2e2; color: #991b1b; }}
    code {{ background: #f1f5f9; padding: 0.1rem 0.3rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="header">
    <h1>EvalForge Agent Report: {html.escape(report.run_name)}</h1>
    <p>Run ID: {html.escape(report.run_id)} | Agent: {html.escape(report.agent_version)} |
       Pass Rate: {report.passed_cases}/{report.total_cases} ({report.pass_rate * 100:.1f}%)</p>
  </div>
  {"".join(rows_html)}
</body>
</html>"""
    dest.write_text(doc, encoding="utf-8")
    return dest

