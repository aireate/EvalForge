"""Async concurrent evaluation runner, pass@k / pass^k trials, and Pytest assertions."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from evalforge.adapters.sandbox import CallableAgentAdapter
from evalforge.core.models import (
    AgentTrace,
    EvalCaseResult,
    EvalRunReport,
    ReliabilityReport,
    TaskSpec,
)
from evalforge.metrics.base import BaseMetric
from evalforge.storage.reporter import render_console_report
from evalforge.storage.sqlite_store import SQLiteRunStore


async def _evaluate_single_trace(
    task: TaskSpec,
    trace: AgentTrace,
    metrics: Sequence[BaseMetric],
) -> EvalCaseResult:
    scores = await asyncio.gather(*(metric.a_measure(task, trace) for metric in metrics))
    return EvalCaseResult(task=task, trace=trace, metrics=list(scores))


async def a_assert_agent(
    task: TaskSpec,
    trace: AgentTrace,
    metrics: Sequence[BaseMetric],
) -> EvalCaseResult:
    """Pytest-friendly async assertion analogous to DeepEval's `assert_test`."""
    result = await _evaluate_single_trace(task, trace, metrics)
    failed = [m for m in result.metrics if not m.passed]
    if failed:
        details = "\n".join(
            f"  - [{m.metric_name}] score={m.score:.2f} < threshold={m.threshold:.2f}: {m.reason}" for m in failed
        )
        raise AssertionError(f"Agent failed evaluation on task '{task.name or task.task_id}':\n{details}")
    return result


def assert_agent(
    task: TaskSpec,
    trace: AgentTrace,
    metrics: Sequence[BaseMetric],
) -> EvalCaseResult:
    """Synchronous Pytest assertion wrapper around `a_assert_agent`."""
    return asyncio.run(a_assert_agent(task, trace, metrics))


async def a_evaluate(
    tasks: Sequence[TaskSpec],
    agent: Callable[[TaskSpec], Any] | CallableAgentAdapter,
    metrics: Sequence[BaseMetric],
    *,
    run_name: str = "default",
    agent_version: str = "v0.1",
    max_concurrency: int = 8,
    trials: int = 1,
    k: int = 1,
    persist_db: str | None = ".evalforge/evalforge.sqlite3",
    show_console: bool = False,
) -> EvalRunReport:
    """Run an agent across a benchmark suite with concurrency control and optional pass@k/pass^k trials."""
    if trials < 1 or k < 1 or k > trials:
        raise ValueError(f"Invalid trial configuration: trials={trials}, k={k} (must satisfy 1 <= k <= trials).")

    adapter = agent if isinstance(agent, CallableAgentAdapter) else CallableAgentAdapter(agent)
    sem = asyncio.Semaphore(max_concurrency)

    async def _run_one_trial(task: TaskSpec) -> EvalCaseResult:
        async with sem:
            trace = await adapter.run(task)
            return await _evaluate_single_trace(task, trace, metrics)

    primary_results: list[EvalCaseResult] = []
    reliability_reports: list[ReliabilityReport] = []

    for task in tasks:
        trial_results = await asyncio.gather(*(_run_one_trial(task) for _ in range(trials)))
        primary_results.append(trial_results[0])
        if trials > 1:
            successes = sum(1 for r in trial_results if r.passed)
            reliability_reports.append(
                ReliabilityReport(
                    task_id=task.name or task.task_id,
                    trials=trials,
                    successes=successes,
                    k=k,
                )
            )

    report = EvalRunReport(
        run_name=run_name,
        agent_version=agent_version,
        results=primary_results,
        reliability=reliability_reports,
    )

    if persist_db:
        SQLiteRunStore(persist_db).save_run(report)
    if show_console:
        render_console_report(report)
    return report


def evaluate(
    tasks: Sequence[TaskSpec],
    agent: Callable[[TaskSpec], Any] | CallableAgentAdapter,
    metrics: Sequence[BaseMetric],
    **kwargs: Any,
) -> EvalRunReport:
    """Synchronous convenience wrapper around `a_evaluate`."""
    return asyncio.run(a_evaluate(tasks, agent, metrics, **kwargs))


def compare_runs(baseline: EvalRunReport, candidate: EvalRunReport) -> dict[str, Any]:
    """Compare two evaluation runs to surface regressions or improvements across metrics."""
    base_avgs = baseline.metric_averages()
    cand_avgs = candidate.metric_averages()
    all_metrics = sorted(set(base_avgs) | set(cand_avgs))
    metric_deltas = {
        m: {
            "baseline": base_avgs.get(m, 0.0),
            "candidate": cand_avgs.get(m, 0.0),
            "delta": round(cand_avgs.get(m, 0.0) - base_avgs.get(m, 0.0), 4),
        }
        for m in all_metrics
    }
    return {
        "baseline_run_id": baseline.run_id,
        "candidate_run_id": candidate.run_id,
        "pass_rate_baseline": baseline.pass_rate,
        "pass_rate_candidate": candidate.pass_rate,
        "pass_rate_delta": round(candidate.pass_rate - baseline.pass_rate, 4),
        "metrics": metric_deltas,
    }
