"""Web 应用服务层的离线测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from researchpilot import application
from researchpilot.config import Settings
from researchpilot.research import WorkflowResult
from researchpilot.web import services as web_services
from researchpilot.web.history import ReportCatalog, TaskHistory
from researchpilot.web.services import (
    ResearchExecution,
    ResearchRequest,
    ResearchRequestError,
    ResearchService,
    build_system_status,
)


def _workflow(
    *,
    request_id: str,
    status: str = "report_ready",
    papers: list[dict] | None = None,
) -> WorkflowResult:
    state = {
        "request_id": request_id,
        "user_query": "What is the method?",
        "papers": papers or [],
        "paper_analyses": [],
        "reproduction_assessments": [],
        "verification_result": None,
    }
    return WorkflowResult(
        request_id=request_id,
        status=status,
        report_markdown=f"# Report {request_id}\n",
        state=state,
    )


@pytest.mark.asyncio
async def test_service_calls_existing_workflow_adapter_and_persists_real_files(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(_env_file=None, provider="echo")
    captured: dict[str, object] = {}

    async def fake_executor(settings_arg, request, *, request_id=None):
        captured["settings"] = settings_arg
        captured["request"] = request
        captured["request_id"] = request_id
        return ResearchExecution(
            workflow=_workflow(request_id=request_id or "missing"),
            warnings=["fixture warning"],
        )

    service = ResearchService(settings, history, executor=fake_executor)
    request = ResearchRequest(
        query="  temporal smoke detection  ",
        mode="offline",
        source="arxiv",
        retrieval="bm25",
        max_papers=3,
        fulltext="off",
        fulltext_paragraphs=7,
        max_retries=2,
        max_model_calls=11,
        max_seconds=45,
    )
    outcome = await service.run(request)

    assert captured["settings"] is settings
    assert captured["request"] is request
    assert captured["request_id"] == outcome.task.task_id
    assert request.query == "temporal smoke detection"
    assert outcome.error is None
    assert outcome.task.status == "completed"
    assert outcome.warnings == ["fixture warning"]
    assert outcome.task.report_path and Path(outcome.task.report_path).is_file()
    assert outcome.task.json_path and Path(outcome.task.json_path).is_file()

    result = json.loads(Path(outcome.task.json_path).read_text(encoding="utf-8"))
    assert result["request_id"] == outcome.task.task_id
    assert Path(outcome.task.report_path).read_text(encoding="utf-8") == (
        f"# Report {outcome.task.task_id}\n"
    )
    metadata = json.loads(
        (Path(outcome.task.output_dir) / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["request"]["source"] == "arxiv"
    assert metadata["request"]["retrieval"] == "bm25"
    assert metadata["warnings"] == ["fixture warning"]


@pytest.mark.asyncio
async def test_workflow_exception_is_handled_and_secret_is_redacted(tmp_path):
    secret = "sk-live-super-secret-value"
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(
        _env_file=None,
        provider="openai",
        api_key=secret,
        model="test-model",
    )

    async def failing_executor(settings_arg, request, *, request_id=None):
        raise RuntimeError(f"provider rejected Bearer {secret}; api_key={secret}")

    service = ResearchService(settings, history, executor=failing_executor)
    outcome = await service.run(ResearchRequest("test query"))

    assert outcome.workflow is None
    assert outcome.task.status == "failed"
    assert outcome.error
    assert secret not in outcome.error
    metadata_text = (Path(outcome.task.output_dir) / "metadata.json").read_text(encoding="utf-8")
    assert secret not in metadata_text
    assert not (Path(outcome.task.output_dir) / "result.json").exists()


@pytest.mark.asyncio
async def test_no_results_is_a_completed_empty_run(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(_env_file=None, provider="echo")

    async def empty_executor(settings_arg, request, *, request_id=None):
        return ResearchExecution(workflow=_workflow(request_id=request_id or "missing"))

    outcome = await ResearchService(
        settings,
        history,
        executor=empty_executor,
    ).run(ResearchRequest("no matching papers"))

    assert outcome.task.status == "completed"
    assert outcome.error is None
    assert outcome.workflow is not None
    assert outcome.workflow.state["papers"] == []


@pytest.mark.asyncio
async def test_timeout_persists_terminal_web_status_and_result(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(_env_file=None, provider="echo")

    async def timed_out_executor(settings_arg, request, *, request_id=None):
        return ResearchExecution(
            workflow=_workflow(request_id=request_id or "missing", status="timed_out"),
        )

    outcome = await ResearchService(settings, history, executor=timed_out_executor).run(
        ResearchRequest("deadline reached")
    )

    assert outcome.error is None
    assert outcome.task.status == "timed_out"
    assert outcome.task.workflow_status == "timed_out"
    assert outcome.task.ended_at
    assert history.get(outcome.task.task_id) == outcome.task
    assert history.load_result(outcome.task.task_id)["status"] == "timed_out"
    assert history.read_report(outcome.task.task_id, "markdown")


@pytest.mark.asyncio
@pytest.mark.parametrize("write_fails", [False, True])
async def test_cancellation_marks_task_interrupted(tmp_path, monkeypatch, write_fails):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(_env_file=None, provider="echo")
    started = asyncio.Event()

    async def suspended_executor(settings_arg, request, *, request_id=None):
        started.set()
        await asyncio.Future()

    if write_fails:

        def fail_to_record(*args, **kwargs):
            raise OSError("unable to write history")

        monkeypatch.setattr(history, "mark_interrupted", fail_to_record)

    service = ResearchService(settings, history, executor=suspended_executor)
    run = asyncio.create_task(service.run(ResearchRequest("cancel this run")))
    await started.wait()
    run.cancel()

    with pytest.raises(asyncio.CancelledError):
        await run

    (saved,) = history.list_tasks()
    if not write_fails:
        assert saved.status == "interrupted"
        assert saved.ended_at
        assert saved.error
    assert history.load_result(saved.task_id) is None


@pytest.mark.asyncio
async def test_service_runs_the_real_offline_workflow_end_to_end(tmp_path):
    """不访问网络，但走真实的仓库、LangGraph 与报告渲染链路。"""
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(
        _env_file=None,
        provider="echo",
        paper_source="mock",
        fulltext_mode="off",
    )
    outcome = await ResearchService(settings, history).run(
        ResearchRequest(
            query="wildfire smoke detection",
            mode="offline",
            source="mock",
            retrieval="keyword",
            max_papers=2,
            fulltext="off",
            max_model_calls=24,
        )
    )

    assert outcome.error is None
    assert outcome.task.status == "completed"
    assert outcome.workflow is not None
    assert outcome.workflow.state["papers"]
    assert outcome.task.report_path and Path(outcome.task.report_path).is_file()
    assert "ResearchPilot 研究报告" in Path(outcome.task.report_path).read_text(encoding="utf-8")


@pytest.mark.asyncio
async def test_invalid_request_is_rejected_before_task_creation(tmp_path):
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    settings = Settings(_env_file=None, provider="echo")

    async def should_not_run(settings_arg, request, *, request_id=None):
        raise AssertionError("executor must not be called")

    service = ResearchService(settings, history, executor=should_not_run)
    with pytest.raises(ResearchRequestError):
        await service.run(ResearchRequest("   "))
    assert history.list_tasks() == []


@pytest.mark.asyncio
async def test_execute_research_passes_request_to_workflow_config(tmp_path, monkeypatch):
    import researchpilot.repositories as repositories

    captured: dict[str, object] = {}

    class DummyRepository:
        def __init__(self):
            self.closed = False

        def close(self):
            self.closed = True

    repository = DummyRepository()

    def fake_build_repository(source, **kwargs):
        captured["source"] = source
        captured["repository_kwargs"] = kwargs
        return repository

    async def fake_run_research(query, **kwargs):
        captured["query"] = query
        captured["run_kwargs"] = kwargs
        return _workflow(request_id=kwargs.get("request_id") or "missing")

    monkeypatch.setattr(repositories, "build_repository", fake_build_repository)
    monkeypatch.setattr(application, "run_research", fake_run_research)
    settings = Settings(
        _env_file=None,
        provider="echo",
        paper_source="arxiv",
        fulltext_mode="off",
        rrf_k=61,
        retrieval_candidate_k=22,
    )
    request = ResearchRequest(
        query="parameter passing",
        source="arxiv",
        retrieval="bm25",
        max_papers=4,
        fulltext="off",
        fulltext_paragraphs=6,
        rrf_k=70,
        candidate_k=30,
        max_retries=2,
        max_model_calls=18,
        max_seconds=75,
    )
    execution = await web_services.execute_research(
        settings,
        request,
        request_id="research-20261017-120000-deadbeef",
    )

    assert captured["query"] == "parameter passing"
    assert captured["source"] == "arxiv"
    config = captured["run_kwargs"]["config"]
    assert config.max_papers == 4
    assert config.retrieval == "bm25"
    assert config.fulltext_paragraphs == 6
    assert config.rrf_k == 70
    assert config.retrieval_candidate_k == 30
    assert config.max_retries == 2
    assert config.max_model_calls == 18
    assert config.max_seconds == 75
    assert captured["run_kwargs"]["request_id"] == "research-20261017-120000-deadbeef"
    assert repository.closed is True
    assert any("全文获取已关闭" in warning for warning in execution.warnings)


def test_system_status_never_exposes_api_key(tmp_path):
    secret = "sk-system-status-must-not-leak"
    settings = Settings(
        _env_file=None,
        provider="openai",
        api_key=secret,
        model="test-model",
    )
    status = build_system_status(settings, tmp_path)
    payload = json.dumps(status.to_dict(), ensure_ascii=False)

    assert status.api_key_required is True
    assert status.api_key_configured is True
    assert status.backend_ok is True
    assert secret not in payload
    assert "***" not in payload
    assert "RESEARCHPILOT_API_KEY" in status.api_key_envs


def test_report_catalog_uses_persisted_web_task_pair(tmp_path):
    reports_root = tmp_path / "reports"
    history = TaskHistory(reports_root / "web_tasks")
    task = history.create({"query": "catalog query"})
    completed = history.complete(task.task_id, _workflow(request_id=task.task_id))

    catalog = ReportCatalog(reports_root)
    entries = catalog.list_reports()
    entry = next(item for item in entries if item.task_id == task.task_id)

    assert entry.query == "catalog query"
    assert entry.json_relative_path == f"web_tasks/{task.task_id}/result.json"
    assert catalog.read_bytes(entry.markdown_relative_path) == (
        Path(completed.report_path or "").read_bytes()
    )
    assert entry.json_relative_path is not None
    assert (
        catalog.read_bytes(entry.json_relative_path) == Path(completed.json_path or "").read_bytes()
    )
