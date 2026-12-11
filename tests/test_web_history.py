"""任务历史与报告路径安全测试。"""

from __future__ import annotations

import json

import pytest

from researchpilot.research import WorkflowResult
from researchpilot.web.history import (
    ReportAccessError,
    ReportCatalog,
    TaskHistory,
    TaskHistoryError,
)


def _workflow(task_id: str) -> WorkflowResult:
    return WorkflowResult(
        request_id=task_id,
        status="report_ready",
        report_markdown="# persisted report\n",
        state={"papers": []},
    )


def test_history_records_status_times_and_actual_outputs(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    task = history.create(
        {
            "query": "history test",
            "mode": "offline",
            "source": "mock",
        }
    )

    assert task.status == "running"
    assert task.ended_at is None
    running = history.get(task.task_id)
    assert running is not None and running.status == "running"

    completed = history.complete(task.task_id, _workflow(task.task_id), warnings=["warning"])
    assert completed.status == "completed"
    assert completed.started_at
    assert completed.ended_at
    assert completed.workflow_status == "report_ready"
    assert completed.warnings == ["warning"]
    assert history.load_result(task.task_id)["request_id"] == task.task_id
    assert history.read_report(task.task_id, "markdown") == b"# persisted report\n"


def test_history_rejects_path_like_task_ids(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")

    with pytest.raises(TaskHistoryError):
        history.get("../../outside")
    with pytest.raises(TaskHistoryError):
        history.read_report("C:\\Windows\\system.ini", "json")


def test_report_catalog_reads_actual_existing_pair(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    markdown = reports / "existing_report.md"
    payload = reports / "existing_report.json"
    markdown.write_bytes(b"# Existing\n")
    payload.write_bytes(json.dumps({"status": "report_ready"}).encode("utf-8"))

    catalog = ReportCatalog(reports)
    entry = catalog.list_reports()[0]

    assert entry.markdown_relative_path == "existing_report.md"
    assert entry.json_relative_path == "existing_report.json"
    assert catalog.read_text(entry.markdown_relative_path) == "# Existing\n"
    assert json.loads(catalog.read_text(entry.json_relative_path))["status"] == "report_ready"


def test_report_catalog_rejects_traversal_and_absolute_paths(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    catalog = ReportCatalog(reports)

    with pytest.raises(ReportAccessError):
        catalog.read_bytes("../secret.md")
    with pytest.raises(ReportAccessError):
        catalog.read_bytes(str(tmp_path / "secret.md"))
    with pytest.raises(ReportAccessError):
        catalog.read_bytes("../../outside.json")


def test_task_history_ignores_malformed_records(tmp_path):
    root = tmp_path / "reports" / "web_tasks"
    history = TaskHistory(root)
    valid = history.create({"query": "valid"})
    broken = root / "research-broken"
    broken.mkdir()
    (broken / "metadata.json").write_text("{not json", encoding="utf-8")

    tasks = history.list_tasks()
    assert [task.task_id for task in tasks] == [valid.task_id]
