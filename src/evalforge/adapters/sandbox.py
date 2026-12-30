"""Agent execution adapters and reproducible Mock Tool Sandbox."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from evalforge.core.models import AgentTrace, TaskSpec
from evalforge.tracing.tracer import TraceContext, trace_tool


class MockToolSandbox:
    """Deterministic tool sandbox with stateful tracking and optional fault injection."""

    def __init__(self, initial_state: dict[str, Any] | None = None) -> None:
        self.state: dict[str, Any] = dict(initial_state or {})
        self._tools: dict[str, Callable[..., Any]] = {}
        self._fail_next: dict[str, str] = {}

    def register(
        self,
        name: str | None = None,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            tool_name = name or fn.__name__

            if inspect.iscoroutinefunction(fn):

                @trace_tool(tool_name)
                async def async_wrapped(*args: Any, **kwargs: Any) -> Any:
                    if tool_name in self._fail_next:
                        err = self._fail_next.pop(tool_name)
                        raise RuntimeError(err)
                    return await fn(self.state, *args, **kwargs)

                self._tools[tool_name] = async_wrapped
                return async_wrapped

            @trace_tool(tool_name)
            def sync_wrapped(*args: Any, **kwargs: Any) -> Any:
                if tool_name in self._fail_next:
                    err = self._fail_next.pop(tool_name)
                    raise RuntimeError(err)
                return fn(self.state, *args, **kwargs)

            self._tools[tool_name] = sync_wrapped
            return sync_wrapped

        return decorator

    def inject_failure_once(self, tool_name: str, message: str = "503 Simulated Tool Failure") -> None:
        """Force the next call to `tool_name` to fail once to test agent error recovery."""
        self._fail_next[tool_name] = message

    def get_tool(self, tool_name: str) -> Callable[..., Any]:
        return self._tools[tool_name]

    @property
    def tools(self) -> dict[str, Callable[..., Any]]:
        return dict(self._tools)


class CallableAgentAdapter:
    """Wraps any sync or async Python callable into a uniform `async run(TaskSpec) -> AgentTrace`."""

    def __init__(self, fn: Callable[..., Any], agent_name: str | None = None) -> None:
        self.fn = fn
        self.agent_name = agent_name or getattr(fn, "__name__", "callable_agent")

    async def run(self, task: TaskSpec) -> AgentTrace:
        with TraceContext(
            agent_name=self.agent_name,
            task_id=task.task_id,
            input_prompt=task.input_prompt,
        ) as trace:
            if inspect.iscoroutinefunction(self.fn):
                raw = await self.fn(task)
            else:
                raw = self.fn(task)

            if isinstance(raw, AgentTrace):
                raw.task_id = task.task_id
                return raw
            if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[1], dict):
                trace.final_output = str(raw[0])
                trace.final_state = dict(raw[1])
            else:
                trace.final_output = "" if raw is None else str(raw)
        return trace
