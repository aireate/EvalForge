"""Trajectory-level metrics: tool selection, argument fidelity, step efficiency, error recovery."""

from __future__ import annotations

from typing import Literal

from evalforge.core.models import AgentTrace, MetricScore, SpanStatus, TaskSpec
from evalforge.metrics.base import BaseMetric


class ToolTrajectoryMetric(BaseMetric):
    """Compares actual tool call trajectory against `task.expected_trajectory`.

    Modes:
    - `in_order`: expected tools must appear in order (extra helper calls allowed, scored by recall & arg match).
    - `exact`: tool sequence length, names, and specified arguments must match 1:1.
    - `any_order`: multiset coverage of expected tool calls regardless of order.
    """

    def __init__(
        self,
        threshold: float = 1.0,
        mode: Literal["in_order", "exact", "any_order"] = "in_order",
    ) -> None:
        super().__init__(threshold=threshold)
        self.mode = mode

    @property
    def name(self) -> str:
        return f"ToolTrajectory[{self.mode}]"

    @staticmethod
    def _args_match(expected_args: dict | None, actual_args: dict) -> bool:
        if not expected_args:
            return True
        return all(actual_args.get(k) == v for k, v in expected_args.items())

    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        expected = task.expected_trajectory
        actual = trace.tool_calls

        if not expected:
            return MetricScore(
                metric_name=self.name,
                score=1.0,
                threshold=self.threshold,
                passed=True,
                reason="No expected tool trajectory defined.",
            )

        if self.mode == "exact":
            if len(actual) != len(expected):
                return MetricScore(
                    metric_name=self.name,
                    score=0.0,
                    threshold=self.threshold,
                    passed=False,
                    reason=f"Expected exactly {len(expected)} tool calls, got {len(actual)}.",
                    evidence_span_ids=[c.span_id for c in actual],
                )
            matches = sum(
                1
                for exp, act in zip(expected, actual, strict=True)
                if exp.tool_name == act.tool_name and self._args_match(exp.expected_args, act.arguments)
            )
            score = round(matches / len(expected), 4)
        elif self.mode == "in_order":
            idx = 0
            for act in actual:
                if idx < len(expected):
                    exp = expected[idx]
                    if exp.tool_name == act.tool_name and self._args_match(exp.expected_args, act.arguments):
                        idx += 1
            score = round(idx / len(expected), 4)
        else:  # any_order
            remaining = list(actual)
            matched = 0
            for exp in expected:
                for i, act in enumerate(remaining):
                    if exp.tool_name == act.tool_name and self._args_match(exp.expected_args, act.arguments):
                        matched += 1
                        remaining.pop(i)
                        break
            score = round(matched / len(expected), 4)

        actual_summary = [f"{c.tool_name}({c.arguments})" for c in actual]
        exp_summary = [f"{e.tool_name}({e.expected_args or '*'})" for e in expected]
        passed = score >= self.threshold
        reason = (
            f"Trajectory matched ({self.mode}): {actual_summary}"
            if passed
            else f"Expected {exp_summary} ({self.mode}), observed {actual_summary}"
        )
        return MetricScore(
            metric_name=self.name,
            score=score,
            threshold=self.threshold,
            passed=passed,
            reason=reason,
            evidence_span_ids=[c.span_id for c in actual],
        )


class StepEfficiencyMetric(BaseMetric):
    """Penalizes redundant loops, exceeding max_steps, or exceeding cost budgets."""

    @property
    def name(self) -> str:
        return "StepEfficiency"

    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        steps = trace.step_count
        if steps > task.max_steps:
            return MetricScore(
                metric_name=self.name,
                score=0.0,
                threshold=self.threshold,
                passed=False,
                reason=f"Exceeded max_steps budget ({steps} > {task.max_steps}).",
            )

        if task.max_cost_usd is not None and trace.total_cost_usd > task.max_cost_usd:
            return MetricScore(
                metric_name=self.name,
                score=0.0,
                threshold=self.threshold,
                passed=False,
                reason=f"Exceeded cost budget (${trace.total_cost_usd:.4f} > ${task.max_cost_usd:.4f}).",
            )

        optimal = task.optimal_steps or (len(task.expected_trajectory) or max(steps, 1))
        if steps <= optimal:
            score = 1.0
        else:
            score = round(max(0.0, optimal / steps), 4)

        return MetricScore(
            metric_name=self.name,
            score=score,
            threshold=self.threshold,
            passed=score >= self.threshold,
            reason=f"Completed in {steps} step(s) (optimal={optimal}, max={task.max_steps}).",
            details={
                "steps": steps,
                "optimal_steps": optimal,
                "total_tokens": trace.total_usage.total_tokens,
                "cost_usd": trace.total_cost_usd,
            },
        )


class ErrorRecoveryMetric(BaseMetric):
    """Checks whether an agent successfully recovers after encountering tool errors."""

    @property
    def name(self) -> str:
        return "ErrorRecovery"

    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        calls = trace.tool_calls
        failed_indices = [i for i, c in enumerate(calls) if c.status != SpanStatus.OK]
        if not failed_indices:
            return MetricScore(
                metric_name=self.name,
                score=1.0,
                threshold=self.threshold,
                passed=True,
                reason="No tool errors occurred during execution.",
            )

        recovered = 0
        evidence: list[str] = []
        for idx in failed_indices:
            failed_call = calls[idx]
            evidence.append(failed_call.span_id)
            later_ok = any(c.tool_name == failed_call.tool_name and c.status == SpanStatus.OK for c in calls[idx + 1 :])
            if later_ok and trace.status == SpanStatus.OK:
                recovered += 1

        score = round(recovered / len(failed_indices), 4)
        return MetricScore(
            metric_name=self.name,
            score=score,
            threshold=self.threshold,
            passed=score >= self.threshold,
            reason=f"Recovered from {recovered}/{len(failed_indices)} tool error(s).",
            evidence_span_ids=evidence,
        )
