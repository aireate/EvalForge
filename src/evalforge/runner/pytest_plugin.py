"""Pytest plugin entry-point registering EvalForge markers and fixtures."""

from __future__ import annotations

import pytest

from evalforge.adapters.sandbox import MockToolSandbox


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "agent_eval: mark test as an EvalForge AI Agent evaluation test case.",
    )


@pytest.fixture
def tool_sandbox() -> MockToolSandbox:
    """Provide a fresh reproducible MockToolSandbox per test."""
    return MockToolSandbox()
