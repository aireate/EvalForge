"""Base metric contract inspired by DeepEval's BaseMetric, upgraded for Agent trajectories."""

from __future__ import annotations

import abc
import asyncio

from evalforge.core.models import AgentTrace, MetricScore, TaskSpec


class BaseMetric(abc.ABC):
    """Abstract base class for all EvalForge metrics."""

    def __init__(self, threshold: float = 0.7) -> None:
        self.threshold = threshold

    @property
    @abc.abstractmethod
    def name(self) -> str: ...

    @abc.abstractmethod
    async def a_measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        """Asynchronously evaluate an AgentTrace against a TaskSpec."""

    def measure(self, task: TaskSpec, trace: AgentTrace) -> MetricScore:
        """Synchronous convenience wrapper around `a_measure`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.a_measure(task, trace))
        raise RuntimeError(
            "Cannot call synchronous `metric.measure()` inside an active event loop; use `await metric.a_measure(...)`."
        )
