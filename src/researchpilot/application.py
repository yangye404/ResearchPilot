"""Application entry point shared by the CLI, workbench and fixed-corpus validation."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from researchpilot.agents.model import ResearchModel, ServiceResearchModel
from researchpilot.config import Settings
from researchpilot.documents import FullTextService, PdfFetcher
from researchpilot.errors import ResearchPilotError
from researchpilot.graph.config import WorkflowConfig
from researchpilot.llm.service import ModelService
from researchpilot.repositories import PaperRepository
from researchpilot.research import WorkflowResult, make_timeout_result, run_research
from researchpilot.runtime import RunContext, WorkflowDeadlineError

SUPPORTED_MODES = ("offline", "live")
SUPPORTED_SOURCES = ("mock", "arxiv")
SUPPORTED_RETRIEVAL = ("keyword", "bm25", "vector", "hybrid")
SUPPORTED_FULLTEXT = ("off", "auto")


class ResearchRequestError(ResearchPilotError, ValueError):
    """Parameters for one research run are invalid."""


@dataclass(frozen=True, slots=True)
class ResearchRequest:
    query: str
    mode: str = "offline"
    source: str | None = None
    retrieval: str | None = None
    max_papers: int = 8
    fulltext: str | None = None
    fulltext_paragraphs: int | None = 10
    rrf_k: int | None = None
    candidate_k: int | None = None
    embedding_model: str | None = None
    embedding_device: str | None = None
    index_dir: str | None = None
    pdf_cache_dir: str | None = None
    max_retries: int = 1
    max_model_calls: int = 24
    max_seconds: float = 120.0

    def __post_init__(self) -> None:
        if not isinstance(self.query, str) or not isinstance(self.mode, str):
            raise ResearchRequestError("研究问题和工作流模式必须为文本")
        object.__setattr__(self, "query", self.query.strip())
        object.__setattr__(self, "mode", self.mode.strip().lower())
        for name in (
            "source",
            "retrieval",
            "fulltext",
            "embedding_model",
            "embedding_device",
            "index_dir",
            "pdf_cache_dir",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, str):
                raise ResearchRequestError(f"{name} 必须为文本")
            value = value.strip()
            if name in {"source", "retrieval", "fulltext"}:
                value = value.lower()
            object.__setattr__(self, name, value or None)

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> ResearchRequest:
        if "query" not in value:
            raise ResearchRequestError("研究问题不能为空")
        return cls(**{item.name: value[item.name] for item in fields(cls) if item.name in value})

    def validate(self) -> None:
        if not self.query:
            raise ResearchRequestError("研究问题不能为空")
        if len(self.query) > 4000:
            raise ResearchRequestError("研究问题过长（最多 4000 字符）")
        for value, choices, label in (
            (self.mode, SUPPORTED_MODES, "工作流模式"),
            (self.source, SUPPORTED_SOURCES, "论文来源"),
            (self.retrieval, SUPPORTED_RETRIEVAL, "检索模式"),
            (self.fulltext, SUPPORTED_FULLTEXT, "全文模式"),
        ):
            if value is not None and value not in choices:
                raise ResearchRequestError(f"{label}必须是 {choices} 之一")

        limits = [
            (self.max_papers, 1, "最大论文数"),
            (self.max_retries, 0, "证据返工上限"),
            (self.max_model_calls, 1, "模型调用预算"),
        ]
        for value, minimum, label in (
            (self.fulltext_paragraphs, 0, "全文段落数"),
            (self.rrf_k, 0, "RRF 常数"),
            (self.candidate_k, 1, "候选池大小"),
        ):
            if value is not None:
                limits.append((value, minimum, label))
        for value, minimum, label in limits:
            if type(value) is not int or value < minimum:
                raise ResearchRequestError(f"{label}必须是大于或等于 {minimum} 的整数")
        if (
            type(self.max_seconds) not in {int, float}
            or self.max_seconds <= 0
            or not math.isfinite(self.max_seconds)
        ):
            raise ResearchRequestError("工作流时长上限必须是大于 0 的有限数值")

    def to_public_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class ResearchExecution:
    workflow: WorkflowResult
    warnings: list[str] = field(default_factory=list)


def _build_fulltext(
    settings: Settings, request: ResearchRequest, config: WorkflowConfig, runtime: RunContext
) -> FullTextService:
    index = None
    if config.retrieval in {"vector", "hybrid"}:
        from researchpilot.embeddings import BGEEmbedding
        from researchpilot.vector_index import ParagraphIndex

        embedding = BGEEmbedding(
            model_name=request.embedding_model or settings.embedding_model,
            device=request.embedding_device or settings.embedding_device,
            batch_size=settings.embedding_batch_size,
        )
        index = ParagraphIndex(embedding, storage_dir=request.index_dir or settings.index_dir)

    runtime.check_active()
    fetcher = PdfFetcher(
        cache_dir=request.pdf_cache_dir or settings.pdf_cache_dir,
        timeout_s=min(settings.pdf_timeout_s, runtime.remaining),
        max_bytes=int(settings.pdf_max_mb * 1024 * 1024),
        max_retries=settings.pdf_max_retries,
    )
    try:
        return FullTextService(
            fetcher,
            max_papers=settings.fulltext_max_papers,
            index=index,
            rrf_k=config.rrf_k,
            candidate_k=config.retrieval_candidate_k,
        )
    except BaseException:
        fetcher.close()
        raise


async def execute_research(
    settings: Settings,
    request: ResearchRequest,
    *,
    request_id: str | None = None,
    model: ResearchModel | None = None,
    repository_factory: Callable[[], PaperRepository] | None = None,
    fulltext_factory: Callable[[], FullTextService] | None = None,
) -> ResearchExecution:
    """Validate and run a request, owning resources produced by its factories."""
    from researchpilot.repositories import build_repository

    request.validate()
    config = WorkflowConfig(
        max_retries=request.max_retries,
        max_model_calls=request.max_model_calls,
        max_seconds=request.max_seconds,
        max_papers=request.max_papers,
        retrieval=request.retrieval or settings.retrieval_mode,
        fulltext_paragraphs=(
            10 if request.fulltext_paragraphs is None else request.fulltext_paragraphs
        ),
        rrf_k=settings.rrf_k if request.rrf_k is None else request.rrf_k,
        retrieval_candidate_k=(
            settings.retrieval_candidate_k if request.candidate_k is None else request.candidate_k
        ),
    )
    runtime = RunContext(max_seconds=config.max_seconds, concurrency=config.concurrency)
    resources = ExitStack()
    fulltext_mode = request.fulltext or settings.fulltext_mode

    def assemble() -> tuple[PaperRepository, FullTextService | None]:
        repository = (
            repository_factory()
            if repository_factory is not None
            else build_repository(
                request.source or settings.paper_source,
                arxiv_timeout_s=min(settings.arxiv_timeout_s, runtime.remaining),
                arxiv_max_retries=settings.arxiv_max_retries,
                arxiv_min_interval_s=settings.arxiv_min_interval_s,
                arxiv_max_results_cap=settings.arxiv_max_results,
            )
        )
        close_repo = getattr(repository, "close", None)
        if callable(close_repo):
            resources.callback(close_repo)
        runtime.check_active()
        if fulltext_mode == "off":
            return repository, None
        fulltext = (
            fulltext_factory()
            if fulltext_factory is not None
            else _build_fulltext(settings, request, config, runtime)
        )
        resources.callback(fulltext.close)
        runtime.check_active()
        return repository, fulltext

    try:
        live_config = settings.resolve() if request.mode == "live" and model is None else None
        setup_timeout = asyncio.timeout(runtime.remaining)
        try:
            async with setup_timeout:
                repository, fulltext = await runtime.run_sync(assemble)
        except (TimeoutError, WorkflowDeadlineError) as exc:
            if not isinstance(exc, WorkflowDeadlineError) and not setup_timeout.expired():
                raise
            return ResearchExecution(
                workflow=make_timeout_result(
                    request.query, config.max_seconds, request_id=request_id
                )
            )

        async def invoke(runtime_model: ResearchModel | None) -> WorkflowResult:
            return await run_research(
                request.query,
                model=runtime_model,
                repository=repository,
                config=config,
                fulltext=fulltext,
                request_id=request_id,
                runtime=runtime,
            )

        if live_config is not None:
            async with ModelService(live_config) as service:
                workflow = await invoke(ServiceResearchModel(service))
        else:
            workflow = await invoke(model)

        warnings: list[str] = []
        if workflow.status != "timed_out" and config.retrieval in {"bm25", "vector", "hybrid"}:
            if fulltext is None:
                warnings.append(
                    "当前检索策略需要全文段落，但全文获取已关闭；本次仅使用标题与摘要。"
                )
            else:
                if fulltext.bm25_index.count == 0:
                    warnings.append(
                        "未解析到可索引的全文段落（PDF 缺失、下载失败或无文本）；"
                        "本次仅使用标题与摘要。"
                    )
                for channel, message in fulltext.index_errors.items():
                    warnings.append(f"{channel} 索引不可用：{message}")
        return ResearchExecution(workflow=workflow, warnings=warnings)
    finally:
        runtime.cancel()
        runtime.close_when_idle(resources.close)
