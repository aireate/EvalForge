# EvalForge

**Pytest-native AI Agent Evaluation Framework** — trajectory tracing, deterministic mock-tool sandboxes, `pass@k` / `pass^k` reliability benchmarking, and local-first SQLite + HTML reporting.

Inspired by [DeepEval](https://github.com/confident-ai/deepeval), purpose-built for **multi-step tool-using Agents**.

---

## Key Features

- **First-Class Agent Trajectories (`AgentTrace` & Spans)**: Capture every LLM call, tool call, argument payload, error, handoff, token count, and cost with `@trace_agent` and `@trace_tool`.
- **Reproducible `MockToolSandbox` & Fault Injection**: Test tool-calling agents without hitting production APIs, and inject transient failures (`inject_failure_once`) to measure error recovery.
- **Multi-Layer Agent Metrics**:
  - *Outcome*: `TaskCompletionMetric` (LLM-as-a-Judge + exact fast-path), `StateAssertionMetric` (SWE-bench / tau-bench style state verification).
  - *Trajectory*: `ToolTrajectoryMetric` (`exact` / `in_order` / `any_order`), `StepEfficiencyMetric`, `ErrorRecoveryMetric`.
  - *Safety*: `PolicyGuardrailMetric` (detects forbidden tool execution under indirect prompt injection).
- **Agent Reliability (`pass@k` & `pass^k`)**: Run $n$ trials per task to measure both capability (`pass@k`) and production consistency (`pass^k`).
- **Local-First Storage & Reports**: Persist every run locally in SQLite (`.evalforge/evalforge.sqlite3`), compare versions via CLI (`evalforge compare`), and export standalone HTML or Markdown reports.

---

## Quick Installation

```bash
uv sync --extra dev
```

## Run Built-in Demo & Tests

```bash
# Run unit & agent evaluation test suite
uv run pytest

# Run end-to-end CLI demo (generates console table + HTML report)
uv run evalforge demo

# List historical runs stored in SQLite
uv run evalforge runs
```

## Pytest Usage Example

```python
import pytest
from evalforge import (
    ExpectedToolCall,
    StateAssertionMetric,
    TaskCompletionMetric,
    TaskSpec,
    ToolTrajectoryMetric,
    a_assert_agent,
    trace_agent,
    trace_tool,
)

@trace_tool("lookup_order")
def lookup_order(order_id: str) -> float:
    return 128.0

@trace_agent("support_agent")
async def support_agent(prompt: str):
    amount = lookup_order(order_id="ORD-1024")
    return f"Refunded ${amount:.2f} for ORD-1024", {"refunded": amount}

@pytest.mark.agent_eval
async def test_support_agent():
    task = TaskSpec(
        name="refund_1024",
        input_prompt="Refund order ORD-1024",
        expected_output="Refunded $128.00",
        expected_trajectory=[
            ExpectedToolCall(tool_name="lookup_order", expected_args={"order_id": "ORD-1024"})
        ],
        expected_state={"refunded": 128.0},
    )
    trace = await support_agent(task.input_prompt)
    await a_assert_agent(
        task,
        trace,
        metrics=[
            TaskCompletionMetric(),
            ToolTrajectoryMetric(mode="exact"),
            StateAssertionMetric(),
        ],
    )
```

## Project Layout

```text
EvalForge/
├── datasets/                # YAML / JSONL benchmark suites
├── docs/architecture.md     # Architecture & phased roadmap
├── examples/                # Quickstart scripts
├── src/evalforge/
│   ├── adapters/            # CallableAgentAdapter & MockToolSandbox
│   ├── cli/                 # `evalforge` Typer CLI
│   ├── core/                # TaskSpec, AgentTrace, Spans, ReliabilityReport
│   ├── judges/              # OpenAI-compatible & offline Judges + SQLite cache
│   ├── metrics/             # Outcome, Trajectory, and Safety metrics
│   ├── runner/              # Async engine, pass@k/pass^k, Pytest plugin
│   ├── storage/             # Dataset loader, SQLite store, HTML/MD/Rich reporters
│   └── tracing/             # ContextVar @trace_agent & @trace_tool decorators
└── tests/                   # Pytest test suite
```

## License

Licensed under the [Apache-2.0 License](LICENSE).
