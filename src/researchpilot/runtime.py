"""Deadline and blocking resource lifetime for a single research run."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future
from contextvars import ContextVar, copy_context
from threading import Event, Lock, Thread
from typing import ParamSpec, TypeVar

from httpx import Timeout

from researchpilot.errors import ResearchPilotError

logger = logging.getLogger(__name__)
P = ParamSpec("P")
T = TypeVar("T")
_active_run: ContextVar[RunContext | None] = ContextVar("active_research_run", default=None)


class WorkflowDeadlineError(ResearchPilotError):
    def __init__(self, max_seconds: float) -> None:
        super().__init__(f"工作流超过 {max_seconds:g} 秒上限")


def _close_resource(callback: Callable[[], None]) -> None:
    try:
        callback()
    except Exception:
        logger.exception("研究运行的资源清理失败")


class RunContext:
    def __init__(self, max_seconds: float, concurrency: int = 3) -> None:
        self.max_seconds = max_seconds
        self.paper_slots = asyncio.Semaphore(concurrency)
        self._deadline = time.monotonic() + max_seconds
        self._cancelled = Event()
        self._lock = Lock()
        self._workers = 0
        self._closing = False
        self._cleanup: list[Callable[[], None]] = []

    @property
    def remaining(self) -> float:
        return max(0.0, self._deadline - time.monotonic())

    def cancel(self) -> None:
        self._cancelled.set()

    def check_active(self) -> None:
        if self._cancelled.is_set():
            raise asyncio.CancelledError
        if self.remaining <= 0:
            raise WorkflowDeadlineError(self.max_seconds)

    def sleep(self, seconds: float) -> None:
        self.check_active()
        self._cancelled.wait(min(seconds, self.remaining))
        self.check_active()

    def close_when_idle(self, callback: Callable[[], None]) -> None:
        """Close run-owned resources after the last blocking worker releases them."""
        with self._lock:
            self._closing = True
            if self._workers:
                self._cleanup.append(callback)
                return
        _close_resource(callback)

    def _worker_finished(self) -> None:
        with self._lock:
            self._workers -= 1
            if self._workers:
                return
            callbacks, self._cleanup = self._cleanup, []
        for callback in callbacks:
            _close_resource(callback)

    async def run_sync(self, func: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        """Await a blocking operation and track its lifetime through cancellation."""
        self.check_active()
        result: Future[T] = Future()
        context = copy_context()

        def worker() -> None:
            if not result.set_running_or_notify_cancel():
                self._worker_finished()
                return
            try:
                self.check_active()
                context.run(_active_run.set, self)
                value = context.run(func, *args, **kwargs)
            except BaseException as exc:
                self._worker_finished()
                result.set_exception(exc)
            else:
                self._worker_finished()
                result.set_result(value)

        with self._lock:
            if self._closing:
                raise asyncio.CancelledError
            self._workers += 1
        # asyncio.run joins its default executor. An abandoned blocking call must
        # not hold the CLI open, and keeps its resources until the worker exits.
        try:
            Thread(target=worker, daemon=True).start()
        except BaseException:
            self._worker_finished()
            raise
        return await asyncio.wrap_future(result)


def check_active_run() -> None:
    """Check cancellation between phases of synchronous work owned by a run."""
    runtime = _active_run.get()
    if runtime is not None:
        runtime.check_active()


def sleep_in_run(seconds: float) -> None:
    runtime = _active_run.get()
    if runtime is None:
        time.sleep(seconds)
    else:
        runtime.sleep(seconds)


def http_timeout_for_run(default: Timeout) -> Timeout:
    runtime = _active_run.get()
    if runtime is None:
        return default
    runtime.check_active()
    remaining = runtime.remaining
    return Timeout(
        **{
            phase: remaining if limit is None else min(limit, remaining)
            for phase, limit in default.as_dict().items()
        }
    )
