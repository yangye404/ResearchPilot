"""Shared request validation and runtime resource ownership."""

from __future__ import annotations

import asyncio
from threading import Event

import pytest

from researchpilot.application import ResearchRequest, ResearchRequestError, execute_research
from researchpilot.config import Settings


@pytest.mark.parametrize(
    "options",
    [{"max_papers": 0}, {"max_seconds": float("nan")}, {"max_model_calls": 0}],
)
async def test_shared_execution_rejects_bad_requests_before_opening_resources(options):
    def repository_factory():
        pytest.fail("invalid requests must not open their repository")

    with pytest.raises(ResearchRequestError):
        await execute_research(
            Settings(_env_file=None),
            ResearchRequest("smoke detection", **options),
            repository_factory=repository_factory,
        )


async def test_setup_timeout_returns_before_blocking_factory_and_releases_resources_later():
    started = Event()
    release = Event()
    closed = Event()
    fulltext_started = Event()

    class Repository:
        def close(self):
            closed.set()

    def repository_factory():
        started.set()
        release.wait(3)
        return Repository()

    def fulltext_factory():
        fulltext_started.set()
        pytest.fail("no more dependencies should open after a timeout")

    try:
        execution = await asyncio.wait_for(
            execute_research(
                Settings(_env_file=None),
                ResearchRequest("smoke detection", fulltext="auto", max_seconds=0.4),
                request_id="setup-timeout",
                repository_factory=repository_factory,
                fulltext_factory=fulltext_factory,
            ),
            timeout=1.5,
        )
        assert started.is_set()
        assert not closed.is_set()
        assert execution.workflow.status == "timed_out"
        assert execution.workflow.request_id == "setup-timeout"
        assert execution.workflow.errors[0]["category"] == "workflow_deadline"
        assert execution.workflow.report_markdown
    finally:
        release.set()
    assert await asyncio.to_thread(closed.wait, 2)
    assert not fulltext_started.is_set()


async def test_failed_dependency_setup_closes_previously_opened_repository():
    closed = Event()

    class Repository:
        def close(self):
            closed.set()

    def fulltext_factory():
        raise OSError("fixture setup failure")

    with pytest.raises(OSError, match="fixture setup failure"):
        await execute_research(
            Settings(_env_file=None),
            ResearchRequest("smoke detection", fulltext="auto"),
            repository_factory=Repository,
            fulltext_factory=fulltext_factory,
        )
    assert closed.is_set()
