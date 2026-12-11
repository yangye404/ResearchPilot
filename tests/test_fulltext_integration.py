"""全文证据与工作流 / 核验 / 报告的集成测试。"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pymupdf

from research_helpers import HookedModel
from researchpilot.agents.verifier import collect_deterministic_issues
from researchpilot.documents import FullTextService, PdfFetcher
from researchpilot.graph.config import WorkflowConfig
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import run_research
from researchpilot.schemas import Paper, PaperAnalysis

QUERY = "请分析 2024—2026 年深度学习烟雾检测研究"

PAGE_ONE = (
    "Abstract\n"
    "We study early smoke detection with a lightweight network.\n"
    "1 Introduction\n"
    "Smoke detection matters for fire safety and is widely studied.\n"
    "2 Method\n"
    "We combine MobileNetV3 with a temporal attention module for smoke detection."
)

PAGE_TWO = (
    "3 Experiments\n"
    "We evaluate on SmokeBench and report 94.2 percent accuracy on the test split.\n"
    "4 Conclusion\n"
    "The method is lightweight and works in real time on a single GPU."
)


def make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=10)
    data = document.tobytes()
    document.close()
    return data


PDF_BYTES = make_pdf([PAGE_ONE, PAGE_TWO])


def _empty_pdf() -> bytes:
    document = pymupdf.open()
    document.new_page()
    data = document.tobytes()
    document.close()
    return data


EMPTY_PDF = _empty_pdf()


def paper(*, pdf_url: str | None = "https://example.test/paper.pdf") -> Paper:
    return Paper(
        paper_id="ft-1",
        title="Deep Learning for Smoke Detection",
        authors=["Dana Wu"],
        year=2024,
        abstract="We report 94.2 percent accuracy on SmokeBench for smoke detection.",
        keywords=["smoke detection", "deep learning"],
        source_url="https://example.test/abs/ft-1",
        pdf_url=pdf_url,
    )


def service_for(tmp_path: Path, payload: bytes, *, status: int = 200) -> FullTextService:
    fetcher = PdfFetcher(
        cache_dir=tmp_path / "cache",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(status, content=payload))
        ),
        max_retries=0,
    )
    return FullTextService(fetcher, max_papers=5)


def analysis_payload(*, quote: str) -> dict:
    return {
        "paper_id": "ft-1",
        "research_problem": "smoke detection",
        "method": "MobileNetV3 with temporal attention",
        "claimed_contributions": ["lightweight detector"],
        "experimental_evidence": ["94.2 percent accuracy on SmokeBench"],
        "limitations": ["not stated in the excerpt"],
        "evidence_refs": ["ft-1"],
        "confidence": 0.6,
        "analysis_basis": "fulltext",
        "evidence_details": [
            {
                "paper_id": "ft-1",
                "source_type": "fulltext",
                "paragraph_id": "p0003",
                "section": "method",
                "page_start": 1,
                "page_end": 1,
                "quote": quote,
            }
        ],
    }


async def test_workflow_uses_fulltext_evidence(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    result = await run_research(
        QUERY,
        repository=MockPaperRepository([paper()]),
        config=WorkflowConfig(),
        fulltext=service,
    )

    assert result.status in {"report_ready", "report_ready_with_issues"}
    summary = result.state["fulltext_status"]["ft-1"]
    assert summary["status"] == "parsed"
    assert summary["page_count"] == 2
    assert summary["paragraph_count"] == 5

    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "fulltext"
    assert analysis["evidence_details"]
    assert any(ref.startswith("ft-1#p") for ref in analysis["evidence_refs"])

    report = result.report_markdown
    assert "原文证据" in report
    assert "p.1" in report
    assert "abstract" in report or "method" in report
    assert "全文段落" in report
    assert result.state["verification_result"]["scope"] in {"fulltext", "mixed"}


async def test_workflow_without_pdf_stays_abstract_only(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    result = await run_research(
        QUERY,
        repository=MockPaperRepository([paper(pdf_url=None)]),
        config=WorkflowConfig(),
        fulltext=service,
    )

    assert result.state["fulltext_status"]["ft-1"]["status"] == "not_available"
    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "abstract"
    assert analysis["evidence_details"] == []
    assert result.state["verification_result"]["scope"] == "abstract_only"
    assert "仅基于标题与摘要" in result.report_markdown


async def test_fabricated_quote_is_caught_by_verifier(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    model = HookedModel(
        hooks={"analyzer": lambda request: analysis_payload(quote="this sentence is invented")}
    )
    result = await run_research(
        QUERY,
        model=model,
        repository=MockPaperRepository([paper()]),
        config=WorkflowConfig(max_retries=0),
        fulltext=service,
    )

    issues = result.state["verification_result"]["issues"]
    assert any(issue["issue_type"] == "fulltext_quote_mismatch" for issue in issues)
    assert result.status == "report_ready_with_issues"


async def test_download_failure_keeps_research_alive(tmp_path):
    service = service_for(tmp_path, b"server error", status=500)
    result = await run_research(
        QUERY,
        repository=MockPaperRepository([paper()]),
        config=WorkflowConfig(),
        fulltext=service,
    )

    assert result.state["fulltext_status"]["ft-1"]["status"] == "download_failed"
    assert result.status in {"report_ready", "report_ready_with_issues"}
    assert len(result.state["papers"]) == 1
    assert result.state["paper_analyses"][0]["analysis_basis"] == "abstract"


async def test_scanned_pdf_is_marked_not_fabricated(tmp_path):
    service = service_for(tmp_path, EMPTY_PDF)
    result = await run_research(
        QUERY,
        repository=MockPaperRepository([paper()]),
        config=WorkflowConfig(),
        fulltext=service,
    )
    summary = result.state["fulltext_status"]["ft-1"]
    assert summary["status"] == "empty_text"
    assert "OCR" in (summary["message"] or "")
    assert result.state["paper_analyses"][0]["analysis_basis"] == "abstract"


async def test_fulltext_result_is_json_serializable(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    result = await run_research(
        QUERY,
        repository=MockPaperRepository([paper()]),
        config=WorkflowConfig(),
        fulltext=service,
    )
    text = json.dumps(result.to_dict(), ensure_ascii=False)
    assert '"analysis_basis": "fulltext"' in text
    assert '"paragraph_id"' in text


def test_fulltext_basis_without_service_is_flagged():
    payload = analysis_payload(quote="anything")
    analysis = PaperAnalysis.model_validate(payload)
    issues = collect_deterministic_issues([paper()], [analysis], [], None)
    assert any(issue.issue_type == "analysis_fulltext_unavailable" for issue in issues)


def test_missing_paragraph_reference_is_flagged(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    service.prepare([paper()])
    payload = analysis_payload(quote="We combine MobileNetV3")
    payload["evidence_details"][0]["paragraph_id"] = "p9999"
    analysis = PaperAnalysis.model_validate(payload)
    issues = collect_deterministic_issues([paper()], [analysis], [], service)
    assert any(issue.issue_type == "fulltext_paragraph_missing" for issue in issues)


def test_valid_quote_passes_deterministic_checks(tmp_path):
    service = service_for(tmp_path, PDF_BYTES)
    service.prepare([paper()])
    paragraph = service.paragraph("ft-1", "p0003")
    assert paragraph is not None
    analysis = PaperAnalysis.model_validate(analysis_payload(quote=paragraph.text[:80]))
    issues = collect_deterministic_issues([paper()], [analysis], [], service)
    assert [issue for issue in issues if issue.issue_type.startswith("fulltext")] == []


async def test_mock_mode_without_fulltext_service_still_works():
    result = await run_research(QUERY, config=WorkflowConfig())
    assert result.status == "report_ready"
    assert result.state.get("fulltext_status") in ({}, None)
    assert "未启用" in result.report_markdown
