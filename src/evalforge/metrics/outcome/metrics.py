"""Outcome-level metrics: final task completion & post-execution environment state assertions."""

from __future__ import annotations

from evalforge.core.models import AgentTrace, MetricScore, SpanStatus, TaskSpec
from evalforge.judges.base import BaseJudgeModel, RuleBasedJudge
from evalforge.metrics.base import BaseMetric


class TaskCompletionMetric(BaseMetric):
    """Evaluates whether the agent fulfilled the user prompt and rubric/expected_output."""

    def __init__(
        self,
        threshold: float = 0.7,
        judge: BaseJudgeModel | None = None,
        exact_substring_fastpath: bool = True,
    ) -> None:
        super().__init__(threshold=threshold)
        self.judge = judge or RuleBasedJudge()
        self.exact_substring_fastpath = exact_substring_fastpath

    @property
    def name(self) -> str:
        return "TaskCompletion"

    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        if trace.status != SpanStatus.OK:
            return MetricScore(
                metric_name=self.name,
                score=0.0,
                threshold=self.threshold,
                passed=False,
                reason=f"Agent execution ended with status={trace.status}: {trace.error_message}",
            )

        if (
            self.exact_substring_fastpath
            and task.expected_output
            and task.expected_output.strip().lower() in trace.final_output.lower()
        ):
            return MetricScore(
                metric_name=self.name,
                score=1.0,
                threshold=self.threshold,
                passed=True,
                reason="Final output directly satisfies expected_output.",
            )

        prompt = (
            f"Task Prompt:\n{task.input_prompt}\n\n"
            f"Rubric:\n{task.rubric or 'Complete the user request accurately.'}\n\n"
            f"Expected Output:\n{task.expected_output or 'N/A'}\n\n"
            f"Actual Output:\n{trace.final_output}\n"
        )
        verdict = await self.judge.a_judge(prompt)
        return MetricScore(
            metric_name=self.name,
            score=verdict.score,
            threshold=self.threshold,
            passed=verdict.score >= self.threshold,
            reason=verdict.reason,
            details={"judge_model": self.judge.model_name},
        )


class StateAssertionMetric(BaseMetric):
    """Deterministic check that `trace.final_state` matches `task.expected_state` (SWE-bench / tau-bench style)."""

    @property
    def name(self) -> str:
        return "StateAssertion"

    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        if not task.expected_state:
            return MetricScore(
                metric_name=self.name,
                score=1.0,
                threshold=self.threshold,
                passed=True,
                reason="No expected_state assertions specified for this task.",
            )

        matched = 0
        mismatches: list[str] = []
        for key, expected_val in task.expected_state.items():
            actual_val = trace.final_state.get(key, "<MISSING>")
            if actual_val == expected_val:
                matched += 1
            else:
                mismatches.append(f"{key}: expected {expected_val!r}, got {actual_val!r}")

        score = round(matched / len(task.expected_state), 4)
        reason = (
            "All environment state assertions matched."
            if not mismatches
            else "State mismatches: " + "; ".join(mismatches)
        )
        return MetricScore(
            metric_name=self.name,
            score=score,
            threshold=self.threshold,
            passed=score >= self.threshold,
            reason=reason,
            details={"matched": matched, "total": len(task.expected_state)},
        )
