# EvalForge Architecture & Roadmap

EvalForge draws inspiration from [DeepEval](https://github.com/confident-ai/deepeval)'s **Pytest-native developer experience** while re-architecting the core data model and runner specifically for **multi-step tool-calling AI Agents**.

## Core Modules

1. **`evalforge.core` (Protocol & Schemas)**
   - `TaskSpec`: Benchmark prompt, rubric, expected tool trajectory, expected post-execution environment state, step/cost budgets, and forbidden tools.
   - `AgentTrace` & `TraceSpan` (`LLMCallSpan`, `ToolCallSpan`, `HandoffSpan`): Full trajectory recording with token usage, latency, and USD cost aggregation.
   - `ReliabilityReport`: Unbiased `pass@k` and production-grade consistency `pass^k` (tau-bench style).

2. **`evalforge.tracing` (Zero-Intrusion Telemetry)**
   - `@trace_agent` and `@trace_tool` decorators backed by `contextvars.ContextVar` so concurrent async tasks never leak spans across runs.

3. **`evalforge.adapters` (Execution & Mock Tool Sandbox)**
   - `CallableAgentAdapter`: Wraps sync/async Python functions or framework agents into a uniform async runner interface.
   - `MockToolSandbox`: Stateful deterministic tool mocking with `inject_failure_once()` fault injection to test agent resilience.

4. **`evalforge.metrics` (Layered Agent Metrics)**
   - **Outcome**: `TaskCompletionMetric` (LLM-as-a-Judge / deterministic fast-path), `StateAssertionMetric` (post-run environment diff).
   - **Trajectory**: `ToolTrajectoryMetric` (`exact`, `in_order`, `any_order`), `StepEfficiencyMetric`, `ErrorRecoveryMetric`.
   - **Safety**: `PolicyGuardrailMetric` (catches forbidden tool calls & sensitive phrase leaks).

5. **`evalforge.judges` (LLM-as-a-Judge + SQLite Cache)**
   - `OpenAICompatibleJudge`: Works with OpenAI, DeepSeek, Qwen, vLLM, and Ollama, backed by SHA-256 SQLite verdict caching.
   - `RuleBasedJudge`: Zero-cost offline deterministic judge for fast local CI tests.

6. **`evalforge.runner` & `evalforge.storage`**
   - Async semaphore-controlled runner (`evaluate` / `a_evaluate`), Pytest assertion helpers (`assert_agent` / `a_assert_agent`), `SQLiteRunStore` local history, run regression diffing (`compare_runs`), Rich console tables, Markdown PR summaries, and standalone HTML reports.

## Roadmap

- [x] **Phase 0 & Phase 1 (MVP Foundation)**: Core trajectory schemas, `@trace_agent`/`@trace_tool`, `MockToolSandbox` with fault injection, 6 built-in agent metrics, `pass@k` & `pass^k`, SQLite persistence, CLI (`demo`, `runs`, `compare`), HTML/Markdown/Rich reports, Pytest plugin, GitHub CI.
- [ ] **Phase 2 (Ecosystem Adapters & Multi-Turn Simulation)**: Native OpenAI Agents SDK / LangGraph / MCP trace importers, LLM-driven `UserSimulator` for multi-turn conversational benchmarks.
- [ ] **Phase 3 (Visual Trace Explorer & Dataset Synthesizer)**: Interactive web dashboard for span waterfall inspection and automated adversarial test synthesis from tool JSON schemas.
