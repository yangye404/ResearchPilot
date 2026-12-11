"""Web 任务记录与报告目录。

任务历史采用每个任务一个目录的轻量文件方案：

``reports/web_tasks/<task_id>/metadata.json``
    任务状态、时间、参数摘要与输出路径；
``report.md`` / ``result.json``
    实际工作流生成的 Markdown 与完整 JSON。

报告读取始终限制在报告根目录内，并拒绝绝对路径、``..`` 与解析后逃逸根目录的
符号链接。这里不生成任何报告内容。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from researchpilot.research import WorkflowResult

_TASK_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{2,95}$")
_REPORT_SUFFIXES = frozenset({".md", ".json"})


class ReportAccessError(ValueError):
    """报告路径非法或不在允许目录内。"""


class TaskHistoryError(ValueError):
    """任务记录无法读取或写入。"""


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        handle.write(content)
    temporary.replace(path)


def _load_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskHistoryError(f"无法读取 JSON 文件 {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise TaskHistoryError(f"JSON 文件 {path.name} 的顶层不是对象")
    return value


@dataclass(slots=True)
class TaskRecord:
    """一条 Web 任务记录。"""

    task_id: str
    task_type: str
    status: str
    query: str
    started_at: str
    ended_at: str | None = None
    workflow_status: str | None = None
    output_dir: str | None = None
    report_path: str | None = None
    json_path: str | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    request: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TaskRecord:
        task_id = str(value.get("task_id") or "")
        query = str(value.get("query") or "")
        started_at = str(value.get("started_at") or "")
        if not task_id or not started_at:
            raise TaskHistoryError("任务元数据缺少 task_id 或 started_at")
        request = value.get("request")
        warnings = value.get("warnings")
        return cls(
            task_id=task_id,
            task_type=str(value.get("task_type") or "research"),
            status=str(value.get("status") or "unknown"),
            query=query,
            started_at=started_at,
            ended_at=_optional_text(value.get("ended_at")),
            workflow_status=_optional_text(value.get("workflow_status")),
            output_dir=_optional_text(value.get("output_dir")),
            report_path=_optional_text(value.get("report_path")),
            json_path=_optional_text(value.get("json_path")),
            error=_optional_text(value.get("error")),
            warnings=[str(item) for item in warnings] if isinstance(warnings, list) else [],
            request=dict(request) if isinstance(request, dict) else {},
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "status": self.status,
            "query": self.query,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "workflow_status": self.workflow_status,
            "output_dir": self.output_dir,
            "report_path": self.report_path,
            "json_path": self.json_path,
            "error": self.error,
            "warnings": list(self.warnings),
            "request": dict(self.request),
        }


def _optional_text(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


class TaskHistory:
    """任务记录的本地文件存储。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def _task_dir(self, task_id: str) -> Path:
        if not _TASK_ID.fullmatch(task_id):
            raise TaskHistoryError(f"非法任务 ID：{task_id!r}")
        candidate = (self.root / task_id).resolve()
        if candidate.parent != self.root:
            raise TaskHistoryError(f"任务路径越界：{task_id!r}")
        return candidate

    def create(
        self,
        request: Mapping[str, Any],
        *,
        task_type: str = "research",
    ) -> TaskRecord:
        """创建一条运行中记录；调用方随后必须标记完成、失败或中断。"""
        now = datetime.now().astimezone()
        task_id = f"research-{now:%Y%m%d-%H%M%S}-{uuid4().hex[:8]}"
        task_dir = self._task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=False)
        record = TaskRecord(
            task_id=task_id,
            task_type=task_type,
            status="running",
            query=str(request.get("query") or ""),
            started_at=now.isoformat(timespec="seconds"),
            output_dir=str(task_dir),
            request=dict(request),
        )
        self._write(record)
        return record

    def _write(self, record: TaskRecord) -> None:
        task_dir = self._task_dir(record.task_id)
        _atomic_write_text(
            task_dir / "metadata.json",
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )

    def get(self, task_id: str) -> TaskRecord | None:
        task_dir = self._task_dir(task_id)
        metadata_path = task_dir / "metadata.json"
        if not metadata_path.is_file():
            return None
        return TaskRecord.from_dict(_load_json_object(metadata_path))

    def list_tasks(self) -> list[TaskRecord]:
        """按开始时间倒序读取任务；损坏的单条记录不会拖垮页面。"""
        if not self.root.is_dir():
            return []
        records: list[TaskRecord] = []
        for child in self.root.iterdir():
            if child.is_symlink() or not child.is_dir():
                continue
            if not _TASK_ID.fullmatch(child.name):
                continue
            metadata_path = child / "metadata.json"
            if not metadata_path.is_file():
                continue
            try:
                records.append(TaskRecord.from_dict(_load_json_object(metadata_path)))
            except TaskHistoryError:
                continue
        records.sort(key=lambda item: item.started_at, reverse=True)
        return records

    def complete(
        self,
        task_id: str,
        workflow: WorkflowResult,
        *,
        warnings: list[str] | None = None,
    ) -> TaskRecord:
        """写入真实工作流产物并更新任务状态。"""
        record = self.get(task_id)
        if record is None:
            raise TaskHistoryError(f"任务不存在：{task_id}")
        task_dir = self._task_dir(task_id)
        report_path = task_dir / "report.md"
        json_path = task_dir / "result.json"
        _atomic_write_text(report_path, workflow.report_markdown)
        _atomic_write_text(
            json_path,
            json.dumps(workflow.to_dict(), ensure_ascii=False, indent=2) + "\n",
        )
        if workflow.status == "timed_out":
            record.status = "timed_out"
        else:
            record.status = "completed" if workflow.succeeded else "failed"
        record.workflow_status = workflow.status
        record.ended_at = _now_iso()
        record.report_path = str(report_path)
        record.json_path = str(json_path)
        record.warnings = list(warnings or [])
        self._write(record)
        return record

    def fail(self, task_id: str, *, error: str) -> TaskRecord:
        record = self.get(task_id)
        if record is None:
            raise TaskHistoryError(f"任务不存在：{task_id}")
        record.status = "failed"
        record.ended_at = _now_iso()
        record.error = error
        self._write(record)
        return record

    def mark_interrupted(self, task_id: str, *, reason: str) -> TaskRecord:
        record = self.get(task_id)
        if record is None:
            raise TaskHistoryError(f"任务不存在：{task_id}")
        record.status = "interrupted"
        record.ended_at = _now_iso()
        record.error = reason
        self._write(record)
        return record

    def load_result(self, task_id: str) -> dict[str, Any] | None:
        result_path = self._task_dir(task_id) / "result.json"
        if not result_path.is_file():
            return None
        return _load_json_object(result_path)

    def read_report(self, task_id: str, kind: str = "markdown") -> bytes | None:
        task_dir = self._task_dir(task_id)
        filename = {"markdown": "report.md", "json": "result.json"}.get(kind)
        if filename is None:
            raise TaskHistoryError(f"未知报告类型：{kind!r}")
        path = task_dir / filename
        if not path.is_file():
            return None
        return path.read_bytes()


@dataclass(frozen=True, slots=True)
class ReportEntry:
    """报告中心的一条真实文件记录。"""

    report_id: str
    title: str
    markdown_relative_path: str
    json_relative_path: str | None
    task_id: str | None
    query: str | None
    task_status: str | None
    generated_at: str
    generated_at_source: str


class ReportCatalog:
    """扫描报告根目录中的真实 Markdown/JSON 文件。"""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def _resolve(self, relative_path: str) -> Path:
        value = (relative_path or "").strip()
        if not value:
            raise ReportAccessError("报告路径不能为空")
        relative = Path(value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ReportAccessError(f"非法报告路径：{relative_path!r}")
        resolved = (self.root / relative).resolve()
        if not resolved.is_relative_to(self.root):
            raise ReportAccessError(f"报告路径越界：{relative_path!r}")
        if resolved.suffix.lower() not in _REPORT_SUFFIXES:
            raise ReportAccessError(f"不允许的报告文件类型：{resolved.suffix!r}")
        return resolved

    def read_bytes(self, relative_path: str) -> bytes:
        path = self._resolve(relative_path)
        if not path.is_file():
            raise ReportAccessError(f"报告文件不存在：{relative_path!r}")
        try:
            return path.read_bytes()
        except OSError as exc:
            raise ReportAccessError(f"无法读取报告文件：{relative_path!r}") from exc

    def read_text(self, relative_path: str) -> str:
        try:
            return self.read_bytes(relative_path).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ReportAccessError(f"报告不是 UTF-8 文本：{relative_path!r}") from exc

    def list_reports(self) -> list[ReportEntry]:
        if not self.root.is_dir():
            return []
        records_by_dir = {
            str(Path(record.output_dir).resolve()): record
            for record in TaskHistory(self.root / "web_tasks").list_tasks()
            if record.output_dir
        }
        entries: list[ReportEntry] = []
        for path in self.root.rglob("*.md"):
            if path.is_symlink() or not path.is_file():
                continue
            try:
                resolved = path.resolve()
                if not resolved.is_relative_to(self.root):
                    continue
                relative = resolved.relative_to(self.root)
            except (OSError, ValueError):
                continue
            record = records_by_dir.get(str(path.parent.resolve()))
            json_relative = self._find_json_pair(path, record=record)
            if record is not None:
                title = record.query or path.parent.name
                generated_at = record.ended_at or record.started_at
                generated_source = "任务记录"
                task_id = record.task_id
                query = record.query
                task_status = record.status
            else:
                title = path.stem.replace("_", " ")
                generated_at = (
                    datetime.fromtimestamp(path.stat().st_mtime)
                    .astimezone()
                    .isoformat(timespec="seconds")
                )
                generated_source = "文件时间"
                task_id = None
                query = None
                task_status = None
            entries.append(
                ReportEntry(
                    report_id=hashlib.sha1(relative.as_posix().encode("utf-8")).hexdigest()[:16],
                    title=title,
                    markdown_relative_path=relative.as_posix(),
                    json_relative_path=json_relative,
                    task_id=task_id,
                    query=query,
                    task_status=task_status,
                    generated_at=generated_at,
                    generated_at_source=generated_source,
                )
            )
        entries.sort(key=lambda item: item.generated_at, reverse=True)
        return entries

    def _find_json_pair(
        self,
        markdown_path: Path,
        *,
        record: TaskRecord | None = None,
    ) -> str | None:
        candidates: list[Path] = []
        if record is not None:
            candidates.append(markdown_path.parent / "result.json")
        candidates.append(markdown_path.with_suffix(".json"))
        if markdown_path.name == "real_validation_report.md":
            candidates.append(markdown_path.parent / "run_manifest.json")
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
                if resolved.is_file() and resolved.is_relative_to(self.root):
                    return resolved.relative_to(self.root).as_posix()
            except (OSError, ValueError):
                continue
        return None


__all__ = [
    "ReportAccessError",
    "ReportCatalog",
    "ReportEntry",
    "TaskHistory",
    "TaskHistoryError",
    "TaskRecord",
]
