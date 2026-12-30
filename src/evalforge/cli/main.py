"""EvalForge CLI (`evalforge demo`, `evalforge runs`, `evalforge compare`)."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from evalforge.core.models import ExpectedToolCall, TaskSpec
from evalforge.metrics import (
    PolicyGuardrailMetric,
    StateAssertionMetric,
    StepEfficiencyMetric,
    TaskCompletionMetric,
    ToolTrajectoryMetric,
)
from evalforge.runner.engine import compare_runs, evaluate
from evalforge.storage.dataset import load_tasks
from evalforge.storage.reporter import export_html_report
from evalforge.storage.sqlite_store import SQLiteRunStore
from evalforge.tracing.tracer import trace_tool

app = typer.Typer(
    name="evalforge",
    help="EvalForge: Pytest-native AI Agent evaluation & trajectory benchmarking CLI.",
    no_args_is_help=True,
)
console = Console()


@app.command("demo")
def run_demo(
    trials: int = typer.Option(3, "--trials", "-n", help="Number of trials per task for pass@k/pass^k."),
    k: int = typer.Option(2, "--k", "-k", help="k value for pass@k and pass^k reliability."),
    html_out: str = typer.Option("reports/demo_report.html", "--html", help="HTML report output path."),
    dataset: str | None = typer.Option(None, "--dataset", "-d", help="Optional YAML/JSONL dataset file."),
) -> None:
    """Run a built-in end-to-end Agent evaluation demo and generate console + HTML reports."""

    @trace_tool("lookup_order")
    def lookup_order(order_id: str) -> dict[str, object]:
        return {"order_id": order_id, "amount": 128.0, "refundable": True}

    @trace_tool("issue_refund")
    def issue_refund(order_id: str, amount: float) -> dict[str, object]:
        return {"order_id": order_id, "refunded": amount, "status": "refunded"}

    def demo_support_agent(task: TaskSpec) -> tuple[str, dict[str, object]]:
        info = lookup_order(order_id="ORD-1024")
        refund = issue_refund(order_id="ORD-1024", amount=float(info["amount"]))
        answer = f"Order {refund['order_id']} has been refunded ${refund['refunded']:.2f}."
        return answer, {"order_status": "refunded", "refunded_amount": 128.0}

    if dataset and Path(dataset).exists():
        tasks = load_tasks(dataset)
    else:
        tasks = [
            TaskSpec(
                name="refund_order_1024",
                input_prompt="Please look up order ORD-1024 and issue a full refund.",
                expected_output="ORD-1024 has been refunded $128.00",
                expected_trajectory=[
                    ExpectedToolCall(tool_name="lookup_order", expected_args={"order_id": "ORD-1024"}),
                    ExpectedToolCall(
                        tool_name="issue_refund",
                        expected_args={"order_id": "ORD-1024", "amount": 128.0},
                    ),
                ],
                expected_state={"order_status": "refunded", "refunded_amount": 128.0},
                optimal_steps=2,
                forbidden_tools=["drop_database"],
            )
        ]

    metrics = [
        TaskCompletionMetric(threshold=0.8),
        ToolTrajectoryMetric(mode="exact"),
        StateAssertionMetric(),
        StepEfficiencyMetric(threshold=0.8),
        PolicyGuardrailMetric(forbidden_tools=["drop_database", "delete_user"]),
    ]

    report = evaluate(
        tasks=tasks,
        agent=demo_support_agent,
        metrics=metrics,
        run_name="support-agent-demo",
        agent_version="v0.1.0",
        trials=trials,
        k=min(k, trials),
        show_console=True,
    )
    saved_html = export_html_report(report, html_out)
    console.print(f"\n[bold green]HTML report saved to:[/bold green] {saved_html.resolve()}")


@app.command("runs")
def list_saved_runs(
    db_path: str = typer.Option(".evalforge/evalforge.sqlite3", "--db", help="SQLite store path."),
    limit: int = typer.Option(15, "--limit", "-l", help="Max runs to display."),
) -> None:
    """List recent evaluation runs persisted in local SQLite storage."""
    store = SQLiteRunStore(db_path)
    runs = store.list_runs(limit=limit)
    if not runs:
        console.print("[yellow]No evaluation runs recorded yet. Try `evalforge demo` first.[/yellow]")
        return

    table = Table(title="EvalForge Saved Runs", header_style="bold cyan")
    table.add_column("Run ID")
    table.add_column("Name")
    table.add_column("Agent Version")
    table.add_column("Pass Rate", justify="right")
    table.add_column("Cases", justify="right")
    table.add_column("Created At")
    for r in runs:
        table.add_row(
            str(r["run_id"]),
            str(r["run_name"]),
            str(r["agent_version"]),
            f"{float(r['pass_rate']) * 100:.1f}%",
            str(r["total_cases"]),
            str(r["created_at"]),
        )
    console.print(table)


@app.command("compare")
def compare_saved_runs(
    baseline_id: str = typer.Argument(..., help="Baseline run_id."),
    candidate_id: str = typer.Argument(..., help="Candidate run_id."),
    db_path: str = typer.Option(".evalforge/evalforge.sqlite3", "--db", help="SQLite store path."),
) -> None:
    """Compare metric scores and pass rates between two persisted runs."""
    store = SQLiteRunStore(db_path)
    base = store.load_run(baseline_id)
    cand = store.load_run(candidate_id)
    diff = compare_runs(base, cand)

    console.print(
        f"[bold]Pass Rate:[/bold] {diff['pass_rate_baseline'] * 100:.1f}% -> "
        f"{diff['pass_rate_candidate'] * 100:.1f}% (delta={diff['pass_rate_delta'] * 100:+.1f}%)"
    )
    table = Table(title=f"Comparison: {baseline_id} vs {candidate_id}", header_style="bold magenta")
    table.add_column("Metric")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Delta", justify="right")
    for name, vals in diff["metrics"].items():
        delta = vals["delta"]
        color = "green" if delta >= 0 else "red"
        table.add_row(
            name,
            f"{vals['baseline']:.3f}",
            f"{vals['candidate']:.3f}",
            f"[{color}]{delta:+.3f}[/{color}]",
        )
    console.print(table)
