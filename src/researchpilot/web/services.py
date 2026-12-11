"""Streamlit 与现有研究工作流之间的薄适配层。

这里通过共享应用服务执行工作流，并记录 Web 任务和报告。
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from researchpilot.application import (
    SUPPORTED_FULLTEXT,
    SUPPORTED_MODES,
    SUPPORTED_RETRIEVAL,
    SUPPORTED_SOURCES,
    ResearchExecution,
    ResearchRequest,
    ResearchRequestError,
    execute_research,
)
from researchpilot.config import Settings
from researchpilot.errors import ConfigError, ResearchPilotError
from researchpilot.research import WorkflowResult
from researchpilot.web.history import TaskHistory, TaskRecord

logger = logging.getLogger(__name__)

_SECRET_PATTERNS = (
    re.compile(r"(?i)(sk-[A-Za-z0-9_-]{6,})"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+"),
    re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)[^\s,;]+"),
)


def sanitize_error_message(exc: BaseException | str, *, secret: str | None = None) -> str:
    """生成可进入页面与任务记录的脱敏错误文本。"""
    message = str(exc)
    if secret:
        message = message.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            message = pattern.sub(r"\1[REDACTED]", message)
        else:
            message = pattern.sub("[REDACTED]", message)
    return message[:1200]


@dataclass(slots=True)
class RunServiceResult:
    task: TaskRecord
    workflow: WorkflowResult | None = None
    warnings: list[str] = field(default_factory=list)
    error: str | None = None


Executor = Callable[..., Awaitable[ResearchExecution]]


class ResearchService:
    """带轻量任务历史的 Web 应用服务。"""

    def __init__(
        self,
        settings: Settings,
        history: TaskHistory,
        *,
        executor: Executor = execute_research,
    ) -> None:
        self.settings = settings
        self.history = history
        self._executor = executor

    async def run(self, request: ResearchRequest) -> RunServiceResult:
        request.validate()
        task = self.history.create(request.to_public_dict())
        secret = (
            self.settings.api_key.get_secret_value() if self.settings.api_key is not None else None
        )
        try:
            execution = await self._executor(
                self.settings,
                request,
                request_id=task.task_id,
            )
        except asyncio.CancelledError:
            try:
                self.history.mark_interrupted(task.task_id, reason="研究任务已取消")
            except Exception as history_exc:
                logger.warning(
                    "Could not persist interruption for task %s: %s",
                    task.task_id,
                    type(history_exc).__name__,
                )
            raise
        except Exception as exc:
            error = sanitize_error_message(exc, secret=secret)
            logger.warning(
                "Research task %s failed with %s",
                task.task_id,
                type(exc).__name__,
            )
            try:
                task = self.history.fail(task.task_id, error=error)
            except Exception as history_exc:
                logger.warning(
                    "Could not persist failure for task %s: %s",
                    task.task_id,
                    type(history_exc).__name__,
                )
            return RunServiceResult(task=task, error=error)

        try:
            task = self.history.complete(
                task.task_id,
                execution.workflow,
                warnings=execution.warnings,
            )
        except Exception as exc:
            error = sanitize_error_message(exc, secret=secret)
            logger.warning(
                "Could not persist result for task %s: %s",
                task.task_id,
                type(exc).__name__,
            )
            try:
                task = self.history.fail(task.task_id, error=f"结果保存失败：{error}")
            except Exception as history_exc:
                logger.warning(
                    "Could not persist save failure for task %s: %s",
                    task.task_id,
                    type(history_exc).__name__,
                )
            return RunServiceResult(
                task=task,
                workflow=execution.workflow,
                warnings=execution.warnings,
                error=f"工作流已返回，但结果保存失败：{error}",
            )
        return RunServiceResult(
            task=task,
            workflow=execution.workflow,
            warnings=execution.warnings,
        )

    def list_tasks(self) -> list[TaskRecord]:
        return self.history.list_tasks()


@dataclass(slots=True)
class SystemStatus:
    provider: str
    model: str | None
    base_url: str | None
    api_key_required: bool
    api_key_configured: bool
    config_ok: bool
    config_error: str | None
    api_key_envs: list[str]
    paper_source: str
    retrieval_mode: str
    fulltext_mode: str
    output_dir: str
    history_dir: str
    pdf_cache_dir: str
    index_dir: str
    index_exists: bool
    backend_ok: bool
    backend_error: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_required": self.api_key_required,
            "api_key_configured": self.api_key_configured,
            "config_ok": self.config_ok,
            "config_error": self.config_error,
            "api_key_envs": list(self.api_key_envs),
            "paper_source": self.paper_source,
            "retrieval_mode": self.retrieval_mode,
            "fulltext_mode": self.fulltext_mode,
            "output_dir": self.output_dir,
            "history_dir": self.history_dir,
            "pdf_cache_dir": self.pdf_cache_dir,
            "index_dir": self.index_dir,
            "index_exists": self.index_exists,
            "backend_ok": self.backend_ok,
            "backend_error": self.backend_error,
        }


def build_system_status(settings: Settings, project_root: str | Path) -> SystemStatus:
    """检查配置、目录与后端初始化，不发起网络请求，也不返回密钥值。"""
    root = Path(project_root).expanduser().resolve()
    preset = None
    preset_error: BaseException | None = None
    try:
        preset = settings.preset()
    except ResearchPilotError as exc:
        preset_error = exc

    resolved = None
    config_error: str | None = (
        sanitize_error_message(preset_error) if preset_error is not None else None
    )
    try:
        resolved = settings.resolve()
    except (ConfigError, ResearchPilotError) as exc:
        config_error = sanitize_error_message(exc)

    backend_error: str | None = None
    try:
        from researchpilot.repositories import build_repository

        repository = build_repository(
            settings.paper_source,
            arxiv_timeout_s=settings.arxiv_timeout_s,
            arxiv_max_retries=settings.arxiv_max_retries,
            arxiv_min_interval_s=settings.arxiv_min_interval_s,
            arxiv_max_results_cap=settings.arxiv_max_results,
        )
        close = getattr(repository, "close", None)
        if callable(close):
            close()
        backend_ok = True
    except Exception as exc:
        backend_ok = False
        backend_error = sanitize_error_message(exc)

    def project_path(value: str) -> Path:
        path = Path(value).expanduser()
        return path if path.is_absolute() else root / path

    index_dir = project_path(settings.index_dir)
    from researchpilot.vector_index import ParagraphIndex

    return SystemStatus(
        provider=settings.provider,
        model=resolved.model
        if resolved
        else (settings.model or (preset.default_model if preset else None)),
        base_url=resolved.base_url
        if resolved
        else (settings.base_url or (preset.base_url if preset else None)),
        api_key_required=bool(preset.requires_api_key) if preset else True,
        api_key_configured=bool(resolved and resolved.api_key),
        config_ok=resolved is not None,
        config_error=config_error,
        api_key_envs=(
            ["RESEARCHPILOT_API_KEY", *preset.api_key_envs] if preset else ["RESEARCHPILOT_API_KEY"]
        ),
        paper_source=settings.paper_source,
        retrieval_mode=settings.retrieval_mode,
        fulltext_mode=settings.fulltext_mode,
        output_dir=str(root / "reports" / "web_tasks"),
        history_dir=str(root / "reports" / "web_tasks"),
        pdf_cache_dir=str(project_path(settings.pdf_cache_dir)),
        index_dir=str(index_dir),
        index_exists=ParagraphIndex.has_snapshot_cache(index_dir),
        backend_ok=backend_ok,
        backend_error=backend_error,
    )


__all__ = [
    "SUPPORTED_FULLTEXT",
    "SUPPORTED_MODES",
    "SUPPORTED_RETRIEVAL",
    "SUPPORTED_SOURCES",
    "ResearchExecution",
    "ResearchRequest",
    "ResearchRequestError",
    "ResearchService",
    "RunServiceResult",
    "SystemStatus",
    "build_system_status",
    "execute_research",
    "sanitize_error_message",
]
