"""LangGraph 节点实现。

节点约定：

* 只写入自己负责的字段；
* 任何可预期的失败都在节点内捕获，转成结构化错误，保证并行分支互不牵连；
* 每次执行都追加一条 ``execution_trace``（节点名、耗时、状态、摘要、错误类别）；
* 预算/超时属于不可恢复错误，会把状态置为 ``failed`` 并路由到失败报告。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import ValidationError

from researchpilot.agents.analyzers import (
    AnalysisValidationError,
    PaperAnalysisAgent,
    ReproductionAgent,
)
from researchpilot.agents.model import (
    AgentError,
    BudgetExceededError,
    ModelGateway,
    ModelOutputError,
)
from researchpilot.agents.planner import PlanValidationError, ResearchPlanner
from researchpilot.agents.verifier import EvidenceVerifier
from researchpilot.documents import FullTextService
from researchpilot.errors import (
    PaperSourceParseError,
    PaperSourceUnavailableError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    RetrievalError,
)
from researchpilot.findings import build_findings
from researchpilot.graph.config import WorkflowConfig
from researchpilot.graph.routing import decide_branches
from researchpilot.graph.state import ResearchState
from researchpilot.report import render_failure_report, render_report
from researchpilot.repositories import DATA_SOURCE_NOTES, PaperRepository
from researchpilot.runtime import RunContext, WorkflowDeadlineError, check_active_run
from researchpilot.schemas import (
    Paper,
    PaperAnalysis,
    PaperParagraph,
    ReproductionAssessment,
    ResearchPlan,
    VerificationResult,
)

T = TypeVar("T")


def classify_node_error(exc: BaseException) -> str:
    """把节点异常归类，便于在报告和遥测里区分根因。"""
    if isinstance(exc, BudgetExceededError):
        return "model_budget_exceeded"
    if isinstance(exc, WorkflowDeadlineError):
        return "workflow_deadline"
    if isinstance(exc, PlanValidationError):
        return "plan_validation"
    if isinstance(exc, AnalysisValidationError):
        return "analysis_validation"
    if isinstance(exc, ValidationError):
        return "model_output_parse"
    if isinstance(exc, ModelOutputError):
        return "model_output_parse"
    if isinstance(exc, PaperSourceUnavailableError):
        return "paper_source_unavailable"
    if isinstance(exc, PaperSourceParseError):
        return "paper_source_parse"
    if isinstance(exc, ProviderAuthError):
        return "provider_auth"
    if isinstance(exc, ProviderRateLimitError):
        return "provider_rate_limit"
    if isinstance(exc, ProviderTimeoutError):
        return "provider_timeout"
    if isinstance(exc, ProviderResponseError):
        return "provider_response"
    if isinstance(exc, ProviderError):
        return "provider_error"
    if isinstance(exc, RetrievalError):
        return "retrieval_error"
    if isinstance(exc, AgentError):
        return "agent_error"
    return "unexpected"


@dataclass(slots=True)
class WorkflowDeps:
    """工作流的全部外部依赖（全部可注入）。"""

    repository: PaperRepository
    gateway: ModelGateway
    planner: ResearchPlanner
    analyzer: PaperAnalysisAgent
    reproduction: ReproductionAgent
    verifier: EvidenceVerifier
    fulltext: FullTextService | None = None

    @classmethod
    def from_model(
        cls,
        model: Any,
        repository: PaperRepository,
        *,
        max_calls: int = 24,
        fulltext: FullTextService | None = None,
    ) -> WorkflowDeps:
        gateway = ModelGateway(model, max_calls=max_calls)
        return cls(
            repository=repository,
            gateway=gateway,
            planner=ResearchPlanner(gateway),
            analyzer=PaperAnalysisAgent(gateway),
            reproduction=ReproductionAgent(gateway),
            verifier=EvidenceVerifier(gateway, fulltext=fulltext),
            fulltext=fulltext,
        )


class ResearchNodes:
    """把依赖与配置绑定成一组 LangGraph 节点函数。"""

    def __init__(
        self, deps: WorkflowDeps, config: WorkflowConfig, *, runtime: RunContext | None = None
    ) -> None:
        self.deps = deps
        self.config = config
        self.runtime = runtime
        self._paragraph_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # 基础设施
    # ------------------------------------------------------------------
    @staticmethod
    def _trace(
        node: str,
        started: float,
        status: str,
        summary: str,
        *,
        error_category: str | None = None,
        retry: bool = False,
    ) -> dict[str, Any]:
        return {
            "node": node,
            "status": status,
            "duration_ms": round((time.perf_counter() - started) * 1000, 1),
            "summary": (summary or "")[:300],
            "error_category": error_category,
            "retry": retry,
        }

    def _ok(
        self,
        node: str,
        started: float,
        summary: str,
        *,
        retry: bool = False,
        **fields: Any,
    ) -> dict[str, Any]:
        return {
            **fields,
            "execution_trace": [self._trace(node, started, "ok", summary, retry=retry)],
        }

    def _err(
        self,
        node: str,
        started: float,
        exc: BaseException,
        category: str,
        *,
        status: str,
        retry: bool = False,
        write_status: bool = True,
    ) -> dict[str, Any]:
        update: dict[str, Any] = {
            "errors": [
                {
                    "node": node,
                    "category": category,
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:1000],
                    "recoverable": status != "failed",
                }
            ],
            "execution_trace": [
                self._trace(
                    node,
                    started,
                    "error",
                    str(exc),
                    error_category=category,
                    retry=retry,
                )
            ],
        }
        if write_status:
            # 并行分支不能写 status：同一步骤里两个分支会互相冲突。
            update["status"] = status
        return update

    def _check_deadline(self, state: ResearchState) -> None:
        if self.runtime is not None:
            self.runtime.check_active()
            return
        started_at = float(state.get("started_at") or time.time())
        if time.time() - started_at > self.config.max_seconds:
            raise WorkflowDeadlineError(self.config.max_seconds)

    async def _run_sync(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self.runtime is None:
            return await asyncio.to_thread(func, *args, **kwargs)
        return await self.runtime.run_sync(func, *args, **kwargs)

    def _target_papers(self, state: ResearchState) -> list[Paper]:
        papers = [Paper.model_validate(item) for item in state.get("papers") or []]
        if state.get("status") == "rework":
            wanted = set(state.get("rework_paper_ids") or [])
            if wanted:
                selected = [paper for paper in papers if paper.paper_id in wanted]
                if selected:
                    return selected
        return papers

    async def _paragraphs_for(self, paper_id: str, query: str) -> list[PaperParagraph]:
        """按研究问题挑选全文段落（关键词或向量检索）。"""
        if self.deps.fulltext is None or self.config.fulltext_paragraphs <= 0:
            return []
        async with self._paragraph_lock:
            return await self._run_sync(
                self.deps.fulltext.search_paragraphs,
                paper_id,
                query,
                limit=self.config.fulltext_paragraphs,
                mode=self.config.retrieval,
            )

    @staticmethod
    def _evidence_paragraphs(state: ResearchState, paper_id: str) -> list[PaperParagraph]:
        return [
            PaperParagraph.model_validate(item)
            for item in (state.get("evidence_paragraphs") or {}).get(paper_id, [])
        ]

    async def _map_papers(
        self,
        node: str,
        plan: ResearchPlan,
        papers: list[Paper],
        fn: Callable[[ResearchPlan, Paper], Awaitable[T]],
    ) -> tuple[list[T], list[dict[str, Any]]]:
        semaphore = (
            self.runtime.paper_slots
            if self.runtime is not None
            else asyncio.Semaphore(self.config.concurrency)
        )

        async def run_one(paper: Paper) -> tuple[T | None, dict[str, Any] | None]:
            async with semaphore:
                try:
                    return await fn(plan, paper), None
                except Exception as exc:  # 单篇失败不影响其他论文
                    return None, {
                        "node": node,
                        "category": classify_node_error(exc),
                        "error_type": type(exc).__name__,
                        "message": f"{paper.paper_id}: {exc}"[:1000],
                        "recoverable": True,
                    }

        results = await asyncio.gather(*(run_one(paper) for paper in papers))
        items = [item for item, _ in results if item is not None]
        errors = [error for _, error in results if error is not None]
        return items, errors

    # ------------------------------------------------------------------
    # 节点
    # ------------------------------------------------------------------
    async def plan_research(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            self._check_deadline(state)
            plan = await self.deps.planner.plan(state["user_query"], now_year=self.config.now_year)
        except Exception as exc:
            return self._err(
                "plan_research",
                started,
                exc,
                classify_node_error(exc),
                status="failed_planning",
            )
        return self._ok(
            "plan_research",
            started,
            f"topic={plan.topic!r} years={plan.year_from}-{plan.year_to}",
            research_plan=plan.model_dump(mode="json"),
            status="planned",
            retry_count=0,
            rework_paper_ids=[],
            rework_branches=[],
        )

    async def retrieve_papers(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            self._check_deadline(state)
            plan = ResearchPlan.model_validate(state.get("research_plan") or {})
            # repository 是同步数据访问层：放到线程中执行，避免网络请求阻塞事件循环。
            outcome = await self._run_sync(
                self.deps.repository.search_detailed,
                plan.search_queries,
                year_from=plan.year_from,
                year_to=plan.year_to,
                limit=self.config.max_papers,
            )
        except Exception as exc:
            return self._err(
                "retrieve_papers",
                started,
                exc,
                classify_node_error(exc),
                status="failed",
            )
        papers = outcome.papers[: self.config.max_papers]
        errors: list[dict[str, Any]] = []
        if outcome.status == "partial":
            errors.append(
                {
                    "node": "retrieve_papers",
                    "category": "paper_source_partial",
                    "error_type": "SearchOutcome",
                    "message": "；".join(outcome.errors)[:1000],
                    "recoverable": True,
                }
            )
        note = DATA_SOURCE_NOTES.get(
            outcome.source, f"论文来源：{outcome.source}，元数据与摘要均由该数据源提供。"
        )
        return self._ok(
            "retrieve_papers",
            started,
            f"hit={len(papers)} source={outcome.source} status={outcome.status}",
            papers=[paper.model_dump(mode="json") for paper in papers],
            search_outcome=outcome.to_dict(),
            data_source_note=note,
            errors=errors,
            status="retrieved" if papers else "no_results",
        )

    async def fetch_fulltext(self, state: ResearchState) -> dict[str, Any]:
        """下载并解析全文。

        单篇失败只记录状态，不改变工作流走向；未启用时直接跳过。
        """
        started = time.perf_counter()
        papers = [Paper.model_validate(item) for item in state.get("papers") or []]
        if self.deps.fulltext is None:
            return self._ok(
                "fetch_fulltext",
                started,
                "全文获取未启用",
                fulltext_status={},
                retrieval_snapshot=None,
                evidence_paragraphs={},
            )
        try:
            self._check_deadline(state)
            plan = ResearchPlan.model_validate(state.get("research_plan") or {})

            def prepare_and_select() -> tuple[dict[str, Any], list[dict[str, Any]]]:
                self.deps.fulltext.prepare(papers)
                selected: dict[str, list[dict[str, Any]]] = {}
                selection_errors: list[dict[str, Any]] = []
                for paper in papers:
                    check_active_run()
                    if not self.deps.fulltext.paragraphs(paper.paper_id):
                        continue
                    try:
                        paragraphs = self.deps.fulltext.analysis_context(
                            paper.paper_id,
                            plan.research_question,
                            limit=self.config.fulltext_paragraphs,
                            mode=self.config.retrieval,
                        )
                    except Exception as exc:
                        selection_errors.append(
                            {
                                "node": "fetch_fulltext",
                                "category": "evidence_retrieval",
                                "error_type": type(exc).__name__,
                                "message": f"{paper.paper_id}: {exc}"[:1000],
                                "recoverable": True,
                            }
                        )
                        paragraphs = self.deps.fulltext.analysis_context(
                            paper.paper_id,
                            plan.research_question,
                            limit=self.config.fulltext_paragraphs,
                            mode="keyword",
                        )
                    selected[paper.paper_id] = [
                        paragraph.model_dump(mode="json") for paragraph in paragraphs
                    ]
                return selected, selection_errors

            evidence_paragraphs, selection_errors = await self._run_sync(prepare_and_select)
        except Exception as exc:
            # 全文属于增强证据，不应让整项研究失败。
            return self._ok(
                "fetch_fulltext",
                started,
                f"全文获取异常：{exc}",
                fulltext_status={},
                retrieval_snapshot=None,
                evidence_paragraphs={},
                errors=[
                    {
                        "node": "fetch_fulltext",
                        "category": classify_node_error(exc),
                        "error_type": type(exc).__name__,
                        "message": str(exc)[:1000],
                        "recoverable": True,
                    }
                ],
            )
        summary = self.deps.fulltext.summary()
        snapshot = self.deps.fulltext.snapshot
        parsed = sum(1 for item in summary.values() if item.get("status") == "parsed")
        pages = sum(int(item.get("page_count") or 0) for item in summary.values())
        index_notes: list[str] = []
        if self.deps.fulltext.index is not None:
            index_notes.append(f"vector={self.deps.fulltext.indexed_paragraphs}")
        index_notes.append(f"bm25={self.deps.fulltext.bm25_index.count}")
        index_note = " " + " ".join(index_notes)
        index_errors = [
            {
                "node": "fetch_fulltext",
                "category": "retrieval_index",
                "error_type": "RetrievalError",
                "message": f"{channel}: {message}"[:1000],
                "recoverable": True,
            }
            for channel, message in self.deps.fulltext.index_errors.items()
        ]
        selected_count = sum(len(items) for items in evidence_paragraphs.values())
        return self._ok(
            "fetch_fulltext",
            started,
            f"parsed={parsed}/{len(papers)} pages={pages} evidence={selected_count}{index_note}",
            fulltext_status=summary,
            retrieval_snapshot=snapshot.metadata() if snapshot is not None else None,
            evidence_paragraphs=evidence_paragraphs,
            errors=[*index_errors, *selection_errors],
        )

    @staticmethod
    def _rework_feedback(state: ResearchState, paper_id: str) -> list[str]:
        if state.get("status") != "rework":
            return []
        verification = state.get("verification_result") or {}
        return [
            f"{issue['issue_type']}: {issue['description']}"
            for issue in verification.get("issues", [])
            if issue.get("requires_rework") and issue.get("paper_id") in (None, paper_id)
        ][:12]

    async def analyze_papers(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        retry = state.get("status") == "rework"
        try:
            self._check_deadline(state)
            plan = ResearchPlan.model_validate(state.get("research_plan") or {})
            papers = self._target_papers(state)

            async def analyze_one(plan_arg: ResearchPlan, paper: Paper) -> PaperAnalysis:
                paragraphs = self._evidence_paragraphs(state, paper.paper_id)
                if not paragraphs:
                    paragraphs = await self._paragraphs_for(
                        paper.paper_id, plan_arg.research_question
                    )
                return await self.deps.analyzer.analyze(
                    plan_arg,
                    paper,
                    fulltext=paragraphs,
                    rework_feedback=self._rework_feedback(state, paper.paper_id),
                )

            analyses, errors = await self._map_papers("analyze_papers", plan, papers, analyze_one)
        except Exception as exc:
            return self._err(
                "analyze_papers",
                started,
                exc,
                classify_node_error(exc),
                status="partial",
                retry=retry,
                write_status=False,
            )
        return self._ok(
            "analyze_papers",
            started,
            f"analyzed={len(analyses)}/{len(papers)} errors={len(errors)}",
            retry=retry,
            paper_analyses=[item.model_dump(mode="json") for item in analyses],
            errors=errors,
        )

    async def assess_reproduction(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        retry = state.get("status") == "rework"
        try:
            self._check_deadline(state)
            plan = ResearchPlan.model_validate(state.get("research_plan") or {})
            papers = self._target_papers(state)

            async def assess_one(plan_arg: ResearchPlan, paper: Paper) -> ReproductionAssessment:
                paragraphs = self._evidence_paragraphs(state, paper.paper_id)
                if not paragraphs:
                    paragraphs = await self._paragraphs_for(
                        paper.paper_id, plan_arg.research_question
                    )
                return await self.deps.reproduction.assess(
                    plan_arg,
                    paper,
                    fulltext=paragraphs,
                    rework_feedback=self._rework_feedback(state, paper.paper_id),
                )

            assessments, errors = await self._map_papers(
                "assess_reproduction", plan, papers, assess_one
            )
        except Exception as exc:
            return self._err(
                "assess_reproduction",
                started,
                exc,
                classify_node_error(exc),
                status="partial",
                retry=retry,
                write_status=False,
            )
        return self._ok(
            "assess_reproduction",
            started,
            f"assessed={len(assessments)}/{len(papers)} errors={len(errors)}",
            retry=retry,
            reproduction_assessments=[item.model_dump(mode="json") for item in assessments],
            errors=errors,
        )

    async def aggregate_results(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        papers = [Paper.model_validate(item) for item in state.get("papers") or []]
        analyses = {item["paper_id"]: item for item in state.get("paper_analyses") or []}
        assessments = {
            item["paper_id"]: item for item in state.get("reproduction_assessments") or []
        }
        missing_analysis = [paper.paper_id for paper in papers if paper.paper_id not in analyses]
        missing_assessment = [
            paper.paper_id for paper in papers if paper.paper_id not in assessments
        ]
        summary = {
            "paper_count": len(papers),
            "analysis_count": len(analyses),
            "assessment_count": len(assessments),
            "missing_analysis": missing_analysis,
            "missing_assessment": missing_assessment,
            "rows": [
                {
                    "paper_id": paper.paper_id,
                    "title": paper.title,
                    "year": paper.year,
                    "source_url": paper.source_url,
                    "is_simulated": paper.is_simulated,
                    "has_analysis": paper.paper_id in analyses,
                    "has_assessment": paper.paper_id in assessments,
                    "difficulty": (assessments.get(paper.paper_id) or {}).get(
                        "estimated_difficulty"
                    ),
                }
                for paper in papers
            ],
        }
        if not papers:
            status = "no_results"
        elif not analyses and not assessments:
            status = "failed"
        elif missing_analysis or missing_assessment:
            status = "partial"
        else:
            status = "aggregated"
        return self._ok(
            "aggregate_results",
            started,
            f"papers={len(papers)} analyses={len(analyses)} assessments={len(assessments)}",
            aggregate_summary=summary,
            status=status,
        )

    async def verify_evidence(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        papers = [Paper.model_validate(item) for item in state.get("papers") or []]
        analyses = [
            PaperAnalysis.model_validate(item) for item in state.get("paper_analyses") or []
        ]
        assessments = [
            ReproductionAssessment.model_validate(item)
            for item in state.get("reproduction_assessments") or []
        ]
        errors: list[dict[str, Any]] = []
        try:
            self._check_deadline(state)
            result = await self.deps.verifier.verify(
                plan=state.get("research_plan") or {},
                papers=papers,
                analyses=analyses,
                assessments=assessments,
            )
        except Exception as exc:
            # 模型复核失败时降级为确定性核验，不让整个工作流崩溃。
            category = classify_node_error(exc)
            errors.append(
                {
                    "node": "verify_evidence",
                    "category": category,
                    "error_type": type(exc).__name__,
                    "message": str(exc)[:1000],
                    "recoverable": True,
                }
            )
            result = EvidenceVerifier.deterministic_only(
                papers,
                analyses,
                assessments,
                reason=category,
                fulltext=self.deps.fulltext,
            )
        return self._ok(
            "verify_evidence",
            started,
            f"passed={result.passed} issues={len(result.issues)}",
            verification_result=result.model_dump(mode="json"),
            errors=errors,
            status="verified",
        )

    async def prepare_rework(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            verification = VerificationResult.model_validate(state.get("verification_result") or {})
        except Exception as exc:
            return self._err(
                "prepare_rework",
                started,
                exc,
                classify_node_error(exc),
                status="partial",
            )
        rework_issues = [issue for issue in verification.issues if issue.requires_rework]
        branches = decide_branches(rework_issues)
        paper_ids = sorted({issue.paper_id for issue in rework_issues if issue.paper_id})
        retry_count = int(state.get("retry_count", 0)) + 1
        return self._ok(
            "prepare_rework",
            started,
            f"retry={retry_count} branches={branches} papers={len(paper_ids)}",
            retry=True,
            retry_count=retry_count,
            rework_paper_ids=paper_ids,
            rework_branches=branches,
            status="rework",
        )

    async def generate_report(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        try:
            verification = state.get("verification_result") or {}
            status = (
                "report_ready" if verification.get("passed", True) else "report_ready_with_issues"
            )
            findings = build_findings(state).model_dump(mode="json")
            report = render_report({**state, "status": status, "findings": findings})
        except Exception as exc:
            return self._err(
                "generate_report",
                started,
                exc,
                classify_node_error(exc),
                status="failed",
            )
        return self._ok(
            "generate_report",
            started,
            f"chars={len(report)} status={status}",
            findings=findings,
            final_report=report,
            status=status,
        )

    async def handle_failure(self, state: ResearchState) -> dict[str, Any]:
        started = time.perf_counter()
        errors = list(state.get("errors") or [])
        reason = errors[-1].get("message", "工作流失败") if errors else "规划阶段未能产出可用结果"
        findings = build_findings(state).model_dump(mode="json")
        report = render_failure_report(
            {**state, "status": "failed", "findings": findings}, reason=str(reason)
        )
        return self._ok(
            "handle_failure",
            started,
            "已生成失败报告",
            findings=findings,
            final_report=report,
            status="failed",
        )
