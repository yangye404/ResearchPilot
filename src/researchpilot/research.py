"""研究工作流的公共入口。

调用方只需要关心 ``run_research``：

* 传入任意满足 ``ResearchModel`` 协议的对象即可切换真实模型 / 离线替身；
* 传入任意实现 ``PaperRepository`` 的数据源即可替换论文来源；
* 不传 ``model`` 时默认使用离线确定性替身，因此**不需要 API Key**。
"""

from __future__ import annotations

import asyncio
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from researchpilot.agents.model import ResearchModel
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.documents import FullTextService
from researchpilot.findings import build_findings
from researchpilot.graph.build import build_research_graph
from researchpilot.graph.config import WorkflowConfig
from researchpilot.graph.nodes import WorkflowDeps
from researchpilot.report import render_failure_report
from researchpilot.repositories import MockPaperRepository, PaperRepository
from researchpilot.runtime import RunContext, WorkflowDeadlineError


@dataclass(slots=True)
class WorkflowResult:
    """一次研究工作流的最终结果。"""

    request_id: str
    status: str
    report_markdown: str
    state: dict[str, Any] = field(repr=False)
    trace: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)
    model_stats: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status in {"report_ready", "report_ready_with_issues"}

    @property
    def node_names(self) -> list[str]:
        return [item.get("node", "") for item in self.trace]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status": self.status,
            "report_markdown": self.report_markdown,
            "trace": self.trace,
            "errors": self.errors,
            "model_stats": self.model_stats,
            "state": self.state,
        }


def build_initial_state(query: str, *, request_id: str | None = None) -> dict[str, Any]:
    """构造工作流初始状态（可 JSON 序列化）。"""
    return {
        "request_id": request_id or uuid4().hex[:12],
        "user_query": query.strip(),
        "started_at": time.time(),
        "research_plan": None,
        "papers": [],
        "fulltext_status": {},
        "retrieval_snapshot": None,
        "evidence_paragraphs": {},
        "paper_analyses": [],
        "reproduction_assessments": [],
        "aggregate_summary": None,
        "verification_result": None,
        "final_report": "",
        "errors": [],
        "execution_trace": [],
        "retry_count": 0,
        "rework_paper_ids": [],
        "rework_branches": [],
        "status": "pending",
        "data_source_note": "",
        "model_stats": {},
    }


def _workflow_result(state: dict[str, Any]) -> WorkflowResult:
    return WorkflowResult(
        request_id=state["request_id"],
        status=state.get("status", "unknown"),
        report_markdown=state.get("final_report", ""),
        state=state,
        trace=list(state.get("execution_trace") or []),
        errors=list(state.get("errors") or []),
        model_stats=state.get("model_stats") or {},
    )


def _timed_out_result(state: dict[str, Any], max_seconds: float) -> WorkflowResult:
    reason = str(WorkflowDeadlineError(max_seconds))
    error = {
        "node": "workflow",
        "category": "workflow_deadline",
        "error_type": "WorkflowDeadlineError",
        "message": reason,
        "recoverable": False,
    }
    trace = {
        "node": "workflow",
        "status": "error",
        "duration_ms": round(max_seconds * 1000, 1),
        "summary": reason,
        "error_category": "workflow_deadline",
        "retry": False,
    }
    state = {
        **state,
        "status": "timed_out",
        "errors": [*(state.get("errors") or []), error],
        "execution_trace": [*(state.get("execution_trace") or []), trace],
        "findings": build_findings(state).model_dump(mode="json"),
    }
    state["final_report"] = render_failure_report(state, reason=reason)
    return _workflow_result(state)


def make_timeout_result(
    query: str, max_seconds: float, *, request_id: str | None = None
) -> WorkflowResult:
    """Render a timeout result when the deadline expires during dependency setup."""
    return _timed_out_result(build_initial_state(query, request_id=request_id), max_seconds)


async def run_research(
    query: str,
    *,
    model: ResearchModel | None = None,
    repository: PaperRepository | None = None,
    config: WorkflowConfig | None = None,
    checkpointer: Any = None,
    request_id: str | None = None,
    fulltext: FullTextService | None = None,
    runtime: RunContext | None = None,
) -> WorkflowResult:
    """执行一次完整的研究工作流。

    默认使用离线替身模型与模拟论文仓库，因此无需任何密钥即可运行。
    """
    if not query or not query.strip():
        raise ValueError("研究问题不能为空")

    settings = config or WorkflowConfig()
    runtime = runtime or RunContext(settings.max_seconds, settings.concurrency)
    deps = WorkflowDeps.from_model(
        model or OfflineResearchModel(),
        repository or MockPaperRepository(),
        max_calls=settings.max_model_calls,
        fulltext=fulltext,
    )
    graph = build_research_graph(deps, settings, checkpointer=checkpointer, runtime=runtime)

    initial = build_initial_state(query, request_id=request_id)
    thread = {"configurable": {"thread_id": initial["request_id"]}}
    final_state = initial
    timeout = asyncio.timeout(runtime.remaining)
    try:
        runtime.check_active()
        states = graph.astream(initial, thread, stream_mode="values")
        async with timeout, aclosing(states) as stream:
            async for state in stream:
                final_state = state
        runtime.check_active()
    except asyncio.CancelledError:
        runtime.cancel()
        raise
    except (TimeoutError, WorkflowDeadlineError) as exc:
        if isinstance(exc, TimeoutError) and not timeout.expired():
            raise
        runtime.cancel()
        final_state["model_stats"] = deps.gateway.stats.to_dict()
        return _timed_out_result(final_state, runtime.max_seconds)
    final_state["model_stats"] = deps.gateway.stats.to_dict()
    return _workflow_result(final_state)


__all__ = ["WorkflowResult", "build_initial_state", "make_timeout_result", "run_research"]
