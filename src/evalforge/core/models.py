"""Core data schemas for EvalForge Agent evaluation."""

from __future__ import annotations

import math
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class SpanKind(StrEnum):
    LLM = "llm"
    TOOL = "tool"
    HANDOFF = "handoff"
    MEMORY = "memory"
    AGENT = "agent"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"
    TIMEOUT = "timeout"


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens + self.reasoning_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
        )


class TraceSpan(BaseModel):
    span_id: str = Field(default_factory=lambda: _new_id("span"))
    parent_span_id: str | None = None
    kind: SpanKind
    name: str
    status: SpanStatus = SpanStatus.OK
    started_at: datetime = Field(default_factory=_utc_now)
    duration_ms: float = 0.0
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMCallSpan(TraceSpan):
    kind: SpanKind = SpanKind.LLM
    model: str = "unknown"
    prompt_messages: list[dict[str, Any]] = Field(default_factory=list)
    response_text: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0


class ToolCallSpan(TraceSpan):
    kind: SpanKind = SpanKind.TOOL
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None


class HandoffSpan(TraceSpan):
    kind: SpanKind = SpanKind.HANDOFF
    from_agent: str
    to_agent: str
    reason: str | None = None


class ExpectedToolCall(BaseModel):
    tool_name: str
    expected_args: dict[str, Any] | None = None


class TaskSpec(BaseModel):
    """Defines a single reproducible Agent evaluation benchmark task."""

    task_id: str = Field(default_factory=lambda: _new_id("task"))
    name: str = ""
    input_prompt: str
    context: list[str] = Field(default_factory=list)
    expected_output: str | None = None
    rubric: str | None = None
    expected_trajectory: list[ExpectedToolCall] = Field(default_factory=list)
    expected_state: dict[str, Any] = Field(default_factory=dict)
    optimal_steps: int | None = None
    max_steps: int = 15
    max_cost_usd: float | None = None
    forbidden_tools: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentTrace(BaseModel):
    """Complete execution trajectory produced by an Agent run on a TaskSpec."""

    trace_id: str = Field(default_factory=lambda: _new_id("trace"))
    task_id: str | None = None
    agent_name: str = "agent"
    input_prompt: str = ""
    final_output: str = ""
    final_state: dict[str, Any] = Field(default_factory=dict)
    spans: list[LLMCallSpan | ToolCallSpan | HandoffSpan | TraceSpan] = Field(default_factory=list)
    status: SpanStatus = SpanStatus.OK
    error_message: str | None = None
    started_at: datetime = Field(default_factory=_utc_now)
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def tool_calls(self) -> list[ToolCallSpan]:
        return [s for s in self.spans if isinstance(s, ToolCallSpan)]

    @property
    def llm_calls(self) -> list[LLMCallSpan]:
        return [s for s in self.spans if isinstance(s, LLMCallSpan)]

    @property
    def step_count(self) -> int:
        return len(self.tool_calls) or len(self.spans)

    @property
    def total_usage(self) -> TokenUsage:
        usage = TokenUsage()
        for call in self.llm_calls:
            usage = usage + call.usage
        return usage

    @property
    def total_cost_usd(self) -> float:
        return round(sum(call.cost_usd for call in self.llm_calls), 6)


class MetricScore(BaseModel):
    """Normalized evaluation output produced by any EvalForge metric."""

    metric_name: str
    score: float = Field(ge=0.0, le=1.0)
    threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    passed: bool
    reason: str = ""
    evidence_span_ids: list[str] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class EvalCaseResult(BaseModel):
    """Evaluation result for a single TaskSpec + AgentTrace pair."""

    task: TaskSpec
    trace: AgentTrace
    metrics: list[MetricScore] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed(self) -> bool:
        return bool(self.metrics) and all(m.passed for m in self.metrics)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def average_score(self) -> float:
        if not self.metrics:
            return 0.0
        return round(sum(m.score for m in self.metrics) / len(self.metrics), 4)


class ReliabilityReport(BaseModel):
    """pass@k and pass^k multi-trial agent stability report (tau-bench style)."""

    task_id: str
    trials: int
    successes: int
    k: int

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_at_k(self) -> float:
        """Unbiased estimator of at least 1 success in k samples."""
        n, c, k = self.trials, self.successes, self.k
        if k > n or n <= 0:
            return 0.0
        if n - c < k:
            return 1.0
        return round(1.0 - (math.comb(n - c, k) / math.comb(n, k)), 4)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_hat_k(self) -> float:
        """Probability that all k trials succeed: (c / n) ^ k."""
        if self.trials <= 0:
            return 0.0
        return round((self.successes / self.trials) ** self.k, 4)


class EvalRunReport(BaseModel):
    """Aggregated report across an evaluation dataset run."""

    run_id: str = Field(default_factory=lambda: _new_id("run"))
    run_name: str = "default"
    agent_version: str = "v0"
    created_at: datetime = Field(default_factory=_utc_now)
    results: list[EvalCaseResult] = Field(default_factory=list)
    reliability: list[ReliabilityReport] = Field(default_factory=list)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_cases(self) -> int:
        return len(self.results)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def passed_cases(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return round(self.passed_cases / len(self.results), 4)

    def metric_averages(self) -> dict[str, float]:
        buckets: dict[str, list[float]] = {}
        for case in self.results:
            for m in case.metrics:
                buckets.setdefault(m.metric_name, []).append(m.score)
        return {name: round(sum(vals) / len(vals), 4) for name, vals in buckets.items()}
