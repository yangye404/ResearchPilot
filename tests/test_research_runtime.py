"""Regression tests for the end-to-end research deadline and cancellation."""

from __future__ import annotations

import asyncio
from threading import Event

import pytest

from researchpilot.graph.config import WorkflowConfig
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import run_research
from researchpilot.runtime import RunContext


async def test_deadline_returns_failure_before_blocking_repository_finishes():
    started = Event()
    release = Event()
    closed = Event()

    class BlockingRepository(MockPaperRepository):
        def search_detailed(self, *args, **kwargs):
            started.set()
            if not release.wait(4):
                raise AssertionError("repository remained blocked too long")
            return super().search_detailed(*args, **kwargs)

    runtime = RunContext(max_seconds=0.75)
    try:
        result = await run_research(
            "Unmatched paper search",
            repository=BlockingRepository([]),
            config=WorkflowConfig(max_seconds=0.75),
            request_id="test-workflow-timeout",
            runtime=runtime,
        )
        runtime.close_when_idle(closed.set)
        assert started.is_set()
        assert not closed.is_set()
        assert result.status == "timed_out"
        assert result.request_id == "test-workflow-timeout"
        assert result.errors[-1]["category"] == "workflow_deadline"
        assert "timed_out" in result.report_markdown
        assert result.state["findings"]["papers"] == []
        assert "plan_research" in result.node_names
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)


async def test_external_cancellation_propagates_and_cancels_model_call():
    started = asyncio.Event()
    stopped = asyncio.Event()

    class BlockingModel:
        async def generate(self, request):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

    runtime = RunContext(max_seconds=10)
    task = asyncio.create_task(
        run_research("Smoke detection", model=BlockingModel(), runtime=runtime)
    )
    await asyncio.wait_for(started.wait(), timeout=3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert stopped.is_set()
    with pytest.raises(asyncio.CancelledError):
        runtime.check_active()
