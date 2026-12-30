"""ContextVar-based zero-intrusion trajectory tracing (inspired by DeepEval @observe)."""

from __future__ import annotations

import functools
import inspect
import time
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from evalforge.core.models import (
    AgentTrace,
    HandoffSpan,
    LLMCallSpan,
    SpanStatus,
    TokenUsage,
    ToolCallSpan,
)

_ACTIVE_TRACE: ContextVar[AgentTrace | None] = ContextVar("_ACTIVE_TRACE", default=None)


def current_trace() -> AgentTrace | None:
    """Return the active AgentTrace in the current execution context, if any."""
    return _ACTIVE_TRACE.get()


class TraceContext:
    """Context manager that captures all nested tool/LLM/handoff spans into an AgentTrace."""

    def __init__(
        self,
        agent_name: str = "agent",
        task_id: str | None = None,
        input_prompt: str = "",
    ) -> None:
        self.trace = AgentTrace(
            agent_name=agent_name,
            task_id=task_id,
            input_prompt=input_prompt,
        )
        self._token: Any = None
        self._start_perf: float = 0.0

    def __enter__(self) -> AgentTrace:
        self._start_perf = time.perf_counter()
        self._token = _ACTIVE_TRACE.set(self.trace)
        return self.trace

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.trace.duration_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 3)
        if exc_val is not None:
            self.trace.status = SpanStatus.ERROR
            self.trace.error_message = str(exc_val)
        if self._token is not None:
            _ACTIVE_TRACE.reset(self._token)


@contextmanager
def trace_run(
    agent_name: str = "agent",
    task_id: str | None = None,
    input_prompt: str = "",
):
    with TraceContext(agent_name=agent_name, task_id=task_id, input_prompt=input_prompt) as trace:
        yield trace


def record_llm_call(
    *,
    model: str,
    prompt_messages: list[dict[str, Any]] | None = None,
    response_text: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: int = 0,
    cost_usd: float = 0.0,
    duration_ms: float = 0.0,
) -> LLMCallSpan:
    span = LLMCallSpan(
        name=f"llm:{model}",
        model=model,
        prompt_messages=prompt_messages or [],
        response_text=response_text,
        usage=TokenUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            reasoning_tokens=reasoning_tokens,
        ),
        cost_usd=cost_usd,
        duration_ms=duration_ms,
    )
    trace = current_trace()
    if trace is not None:
        trace.spans.append(span)
    return span


def record_handoff(*, from_agent: str, to_agent: str, reason: str | None = None) -> HandoffSpan:
    span = HandoffSpan(
        name=f"handoff:{from_agent}->{to_agent}",
        from_agent=from_agent,
        to_agent=to_agent,
        reason=reason,
    )
    trace = current_trace()
    if trace is not None:
        trace.spans.append(span)
    return span


def _bind_arguments(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    try:
        sig = inspect.signature(fn)
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return {k: v for k, v in bound.arguments.items() if k != "self"}
    except Exception:
        return {"args": list(args), **kwargs}


def trace_tool(name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator that automatically records sync or async tool invocations into the active trace."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or fn.__name__

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                bound_args = _bind_arguments(fn, args, kwargs)
                start = time.perf_counter()
                try:
                    result = await fn(*args, **kwargs)
                    span = ToolCallSpan(
                        name=f"tool:{tool_name}",
                        tool_name=tool_name,
                        arguments=bound_args,
                        output=result,
                        status=SpanStatus.OK,
                        duration_ms=round((time.perf_counter() - start) * 1000.0, 3),
                    )
                    if (trace := current_trace()) is not None:
                        trace.spans.append(span)
                    return result
                except Exception as exc:
                    span = ToolCallSpan(
                        name=f"tool:{tool_name}",
                        tool_name=tool_name,
                        arguments=bound_args,
                        status=SpanStatus.ERROR,
                        error_message=str(exc),
                        duration_ms=round((time.perf_counter() - start) * 1000.0, 3),
                    )
                    if (trace := current_trace()) is not None:
                        trace.spans.append(span)
                    raise

            return async_wrapper

        @functools.wraps(fn)
        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            bound_args = _bind_arguments(fn, args, kwargs)
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                span = ToolCallSpan(
                    name=f"tool:{tool_name}",
                    tool_name=tool_name,
                    arguments=bound_args,
                    output=result,
                    status=SpanStatus.OK,
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 3),
                )
                if (trace := current_trace()) is not None:
                    trace.spans.append(span)
                return result
            except Exception as exc:
                span = ToolCallSpan(
                    name=f"tool:{tool_name}",
                    tool_name=tool_name,
                    arguments=bound_args,
                    status=SpanStatus.ERROR,
                    error_message=str(exc),
                    duration_ms=round((time.perf_counter() - start) * 1000.0, 3),
                )
                if (trace := current_trace()) is not None:
                    trace.spans.append(span)
                raise

        return sync_wrapper

    return decorator


def trace_agent(agent_name: str | None = None) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Wrap an agent callable so invoking it returns or populates an AgentTrace automatically."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        resolved_name = agent_name or fn.__name__

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_agent(prompt: str, *args: Any, **kwargs: Any) -> AgentTrace:
                with TraceContext(agent_name=resolved_name, input_prompt=prompt) as trace:
                    output = await fn(prompt, *args, **kwargs)
                    if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict):
                        trace.final_output = str(output[0])
                        trace.final_state = output[1]
                    else:
                        trace.final_output = str(output)
                return trace

            return async_agent

        @functools.wraps(fn)
        def sync_agent(prompt: str, *args: Any, **kwargs: Any) -> AgentTrace:
            with TraceContext(agent_name=resolved_name, input_prompt=prompt) as trace:
                output = fn(prompt, *args, **kwargs)
                if isinstance(output, tuple) and len(output) == 2 and isinstance(output[1], dict):
                    trace.final_output = str(output[0])
                    trace.final_state = output[1]
                else:
                    trace.final_output = str(output)
            return trace

        return sync_agent

    return decorator
