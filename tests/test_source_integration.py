"""数据源与工作流/报告/CLI 的集成测试（全部离线）。"""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import ValidationError

from researchpilot.__main__ import main
from researchpilot.config import Settings
from researchpilot.graph.config import WorkflowConfig
from researchpilot.report import ARXIV_DISCLAIMER, render_failure_report, render_report
from researchpilot.repositories import ArxivRepository, build_repository
from researchpilot.research import run_research

QUERY = "wildfire smoke detection deep learning"

ATOM_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>ArXiv Query Results</title>
  <entry>
    <id>http://arxiv.org/abs/2401.09999v2</id>
    <published>2024-03-11T09:30:00Z</published>
    <updated>2024-03-11T09:30:00Z</updated>
    <title>Deep Learning for Wildfire Smoke Detection</title>
    <summary>We propose a smoke detection network evaluated on a wildfire dataset
    with 91.5% accuracy. No code is released and compute details are not reported.</summary>
    <author><name>Dana Wu</name></author>
    <author><name>Eli Park</name></author>
    <arxiv:primary_category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CV"/>
    <category term="cs.LG"/>
    <link href="https://arxiv.org/abs/2401.09999v2" rel="alternate" type="text/html"/>
    <link title="pdf" href="https://arxiv.org/pdf/2401.09999v2" rel="related"
          type="application/pdf"/>
  </entry>
</feed>
"""

EMPTY_FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>ArXiv</title></feed>
"""


def _arxiv_repo(*, status: int = 200, body: str = ATOM_FEED, retries: int = 0):
    transport = httpx.MockTransport(lambda request: httpx.Response(status, text=body))
    return ArxivRepository(
        client=httpx.Client(transport=transport),
        max_retries=retries,
        min_interval_s=0.0,
        sleep=lambda _seconds: None,
    )


async def test_workflow_uses_arxiv_repository_end_to_end():
    repo = _arxiv_repo()
    result = await run_research(QUERY, repository=repo, config=WorkflowConfig())
    assert result.status in {"report_ready", "report_ready_with_issues"}
    papers = result.state["papers"]
    assert len(papers) == 1
    assert papers[0]["source"] == "arxiv"
    assert papers[0]["paper_id"] == "2401.09999"
    assert result.state["search_outcome"]["source"] == "arxiv"
    assert "arxiv" in result.report_markdown
    assert "2401.09999" in result.report_markdown
    assert "https://arxiv.org/pdf/2401.09999v2" in result.report_markdown
    assert ARXIV_DISCLAIMER in result.report_markdown
    assert "未获取或解析全文" in result.report_markdown


async def test_workflow_with_arxiv_empty_result_is_honest():
    result = await run_research(
        QUERY, repository=_arxiv_repo(body=EMPTY_FEED), config=WorkflowConfig()
    )
    assert result.status == "report_ready"
    assert result.state["papers"] == []
    assert result.state["search_outcome"]["status"] == "empty"
    assert "未检索到匹配论文" in result.report_markdown
    assert "模拟" not in result.report_markdown.split("## 8")[0]


async def test_workflow_reports_source_failure_instead_of_empty_result():
    result = await run_research(
        QUERY, repository=_arxiv_repo(status=503, body="down"), config=WorkflowConfig()
    )
    assert result.status == "failed"
    assert "paper_source_unavailable" in {error["category"] for error in result.errors}
    assert "失败" in result.report_markdown
    assert "未检索到匹配论文" not in result.report_markdown


async def test_arxiv_result_is_json_serializable():
    result = await run_research(QUERY, repository=_arxiv_repo(), config=WorkflowConfig())
    text = json.dumps(result.to_dict(), ensure_ascii=False)
    assert '"source": "arxiv"' in text
    for marker in ("sk-", "Authorization", "Bearer"):
        assert marker not in text


def test_report_contains_abstract_only_boundary():
    state = {
        "request_id": "t1",
        "status": "report_ready",
        "user_query": QUERY,
        "research_plan": {
            "research_question": QUERY,
            "topic": "smoke detection",
            "year_from": 2024,
            "year_to": 2026,
            "research_goals": ["compare"],
            "search_queries": ["smoke detection"],
            "constraints": [],
        },
        "papers": [
            {
                "paper_id": "2401.09999",
                "title": "Deep Learning for Wildfire Smoke Detection",
                "authors": ["Dana Wu", "Eli Park"],
                "year": 2024,
                "published_date": "2024-03-11",
                "abstract": "abstract",
                "keywords": [],
                "source_url": "https://arxiv.org/abs/2401.09999v2",
                "pdf_url": "https://arxiv.org/pdf/2401.09999v2",
                "categories": ["cs.CV"],
                "doi": None,
                "code_url": None,
                "is_simulated": False,
                "source": "arxiv",
            }
        ],
        "paper_analyses": [],
        "reproduction_assessments": [],
        "verification_result": {},
        "search_outcome": {"status": "ok", "source": "arxiv", "considered": 1},
        "data_source_note": "arXiv",
    }
    report = render_report(state)
    assert "| 来源 |" in report
    assert "真实元数据" in report
    assert "- **分类**：cs.CV" in report
    assert "- **PDF**：https://arxiv.org/pdf/2401.09999v2" in report


def test_report_keeps_mock_wording_for_mock_source():
    state = {
        "status": "report_ready",
        "papers": [
            {
                "paper_id": "mock-1",
                "title": "Mock Paper",
                "authors": [],
                "year": 2024,
                "abstract": "",
                "keywords": [],
                "source_url": "https://example.invalid/mock",
                "source": "mock",
                "is_simulated": True,
            }
        ],
        "research_plan": {},
    }
    report = render_report(state)
    assert "模拟数据" in report
    assert "example.invalid" in report


def test_failure_report_for_source_error_is_not_dressed_as_mock_data():
    state = {
        "request_id": "t-fail",
        "status": "failed",
        "papers": [],
        "errors": [
            {
                "node": "retrieve_papers",
                "category": "paper_source_unavailable",
                "error_type": "PaperSourceUnavailableError",
                "message": "arXiv 返回 HTTP 429",
            }
        ],
        "execution_trace": [],
    }
    report = render_failure_report(state, reason="arXiv 返回 HTTP 429")
    assert "模拟论文数据集" not in report
    assert "未获取到任何论文数据" in report
    assert "arXiv 可能限流" in report
    assert "API Key" not in report


class TestCliAndConfig:
    def test_cli_research_accepts_source_flag(self, tmp_path):
        out = tmp_path / "report.md"
        code = main(["research", QUERY, "--source", "mock", "--out", str(out)])
        assert code == 0
        assert out.exists()
        assert "模拟" in out.read_text(encoding="utf-8")

    def test_existing_cli_commands_still_parse(self):
        from researchpilot.__main__ import _build_parser

        parser = _build_parser()
        for command in ("config", "health", "probe-tools"):
            assert parser.parse_args([command]).command == command
        assert parser.parse_args(["chat", "hi"]).command == "chat"
        assert parser.parse_args(["research", "q"]).source is None

    def test_cli_rejects_unknown_source(self):
        with pytest.raises(SystemExit):
            main(["research", QUERY, "--source", "semantic-scholar"])

    def test_settings_paper_source_defaults_to_mock(self, settings_factory):
        assert settings_factory(paper_source="mock").paper_source == "mock"
        assert settings_factory(paper_source="arxiv").paper_source == "arxiv"

    def test_settings_rejects_unknown_paper_source(self, settings_factory):
        with pytest.raises(ValidationError):
            settings_factory(paper_source="semantic-scholar")

    def test_factory_selection_is_explicit(self):
        assert build_repository("mock").source == "mock"
        repo = build_repository("arxiv")
        try:
            assert repo.source == "arxiv"
        finally:
            repo.close()

    def test_settings_environment_variable_is_read(self, monkeypatch, settings_factory):
        monkeypatch.setenv("RESEARCHPILOT_PAPER_SOURCE", "arxiv")
        assert settings_factory().paper_source == "arxiv"


def test_arity_of_settings_paper_source_field():
    assert "paper_source" in Settings.model_fields
