"""阶段五：证据驱动分析、核验、复现评估与报告集成。"""

from __future__ import annotations

import json
import os

import httpx

from research_helpers import HookedModel
from researchpilot.agents.analyzers import PaperAnalysisAgent, ReproductionAgent
from researchpilot.agents.model import ModelGateway, ModelOutputError
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.agents.verifier import (
    collect_citation_verifications,
    collect_claim_verifications,
    collect_deterministic_issues,
    detect_claim_conflicts,
    merge_verification,
)
from researchpilot.graph.config import WorkflowConfig
from researchpilot.report import render_report
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import run_research
from researchpilot.schemas import (
    AnalysisClaim,
    EvidenceRef,
    PaperAnalysis,
    ReproductionItem,
    ResearchPlan,
    VerificationResult,
)
from stage5_fixture import (
    FIXTURE_PAPER_ID,
    TEST_PAPER,
    TEST_PARAGRAPHS,
    build_fixture_fulltext,
)

PLAN = ResearchPlan(
    research_question="How does temporal attention affect smoke detection?",
    topic="temporal smoke detection",
    year_from=2024,
    year_to=2026,
    research_goals=["analyze evidence", "assess reproduction"],
    search_queries=["temporal smoke detection"],
)


def _analysis(
    *,
    claims: list[AnalysisClaim] | None = None,
    details: list[EvidenceRef] | None = None,
    basis: str = "fulltext",
) -> PaperAnalysis:
    claim_items = list(claims or [])
    refs = sorted({ref for claim in claim_items for ref in claim.evidence_refs})
    return PaperAnalysis(
        paper_id=FIXTURE_PAPER_ID,
        research_background="Early smoke detection is critical for fire safety.",
        research_problem="Early wildfire smoke recognition under limited annotations.",
        prior_work_limitations=["Prior single-frame detectors are limited."],
        architecture="MobileNetV3 encoder with temporal attention.",
        key_components=["MobileNetV3 encoder", "temporal attention"],
        method="Three-frame temporal aggregation.",
        claimed_contributions=["A lightweight temporal detector."],
        datasets=["SmokeBench"],
        experimental_setup=["70/15/15 train/validation/test split."],
        evaluation_metrics=["accuracy", "F1"],
        experimental_evidence=["93.5% accuracy and 0.91 F1."],
        main_results=["93.5% accuracy and 0.91 F1."],
        ablation_studies=["Removing temporal attention reduces accuracy to 87.2%."],
        limitations=["Sensitive to night-time illumination."],
        unanswered_questions=["Training duration is not reported."],
        evidence_refs=refs or [FIXTURE_PAPER_ID],
        confidence=0.7,
        analysis_basis=basis,
        evidence_details=list(details or []),
        claims=claim_items,
        analyzed_paragraph_ids=[item.paragraph_id for item in TEST_PARAGRAPHS],
    )


async def test_fulltext_analysis_covers_required_research_dimensions():
    model = HookedModel()
    result = await run_research(
        "How does temporal attention affect smoke detection?",
        model=model,
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )

    assert result.status == "report_ready"
    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "fulltext"
    assert analysis["analyzed_paragraph_ids"]
    assert analysis["research_background"]
    assert analysis["prior_work_limitations"]
    assert analysis["architecture"]
    assert analysis["datasets"]
    assert analysis["experimental_setup"]
    assert analysis["evaluation_metrics"]
    assert analysis["main_results"]
    assert analysis["ablation_studies"]
    assert analysis["limitations"]
    assert analysis["unanswered_questions"]
    assert analysis["claims"]
    assert result.state["verification_result"]["verified_citations"]
    assert result.state["verification_result"]["scope"] == "fulltext"


async def test_abstract_only_mode_is_explicitly_labeled():
    paper = TEST_PAPER.model_copy(update={"pdf_url": None})
    result = await run_research(
        "How does temporal attention affect smoke detection?",
        repository=MockPaperRepository([paper]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )

    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "abstract"
    assert analysis["evidence_details"] == []
    assert result.state["verification_result"]["scope"] == "abstract_only"
    assert "仅基于标题与摘要" in result.report_markdown
    assert "未获取或解析全文" in result.report_markdown


def test_nonexistent_paragraph_is_rejected():
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    detail = EvidenceRef(
        paper_id=FIXTURE_PAPER_ID,
        source_type="fulltext",
        paragraph_id="p9999",
        section="results",
        page_start=2,
        page_end=2,
        quote="The model reports 93.5% accuracy.",
    )
    claim = AnalysisClaim(
        claim_id="c001",
        category="result",
        statement="The model reports 93.5% accuracy.",
        status="supported",
        evidence_refs=[f"{FIXTURE_PAPER_ID}#p9999"],
    )
    analysis = _analysis(claims=[claim], details=[detail])

    issues = collect_deterministic_issues([TEST_PAPER], [analysis], [], service)
    citations = collect_citation_verifications([TEST_PAPER], [analysis], [], service)
    claim_checks = collect_claim_verifications([TEST_PAPER], [analysis], service)

    assert any(issue.issue_type == "fulltext_paragraph_missing" for issue in issues)
    assert citations[0].verdict == "invalid"
    assert claim_checks[0].verdict == "invalid_citation"


def test_quote_and_page_section_mismatches_are_rejected():
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    quote_detail = EvidenceRef(
        paper_id=FIXTURE_PAPER_ID,
        source_type="fulltext",
        paragraph_id="p0006",
        section="results",
        page_start=2,
        page_end=2,
        quote="This sentence was never in the paragraph.",
    )
    metadata_detail = EvidenceRef(
        paper_id=FIXTURE_PAPER_ID,
        source_type="fulltext",
        paragraph_id="p0006",
        section="method",
        page_start=1,
        page_end=1,
        quote="The model reports 93.5% accuracy",
    )

    quote_issues = collect_deterministic_issues(
        [TEST_PAPER],
        [
            _analysis(details=[quote_detail]),
        ],
        [],
        service,
    )
    metadata_issues = collect_deterministic_issues(
        [TEST_PAPER],
        [
            _analysis(details=[metadata_detail]),
        ],
        [],
        service,
    )

    assert any(issue.issue_type == "fulltext_quote_mismatch" for issue in quote_issues)
    assert any(issue.issue_type == "fulltext_metadata_mismatch" for issue in metadata_issues)


def test_overreach_and_unsupported_numbers_are_rejected():
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    detail = EvidenceRef(
        paper_id=FIXTURE_PAPER_ID,
        source_type="fulltext",
        paragraph_id="p0006",
        section="results",
        page_start=2,
        page_end=2,
        quote=TEST_PARAGRAPHS[5].text,
    )
    overreach = AnalysisClaim(
        claim_id="c001",
        category="result",
        statement="The method works for all smoke types and conditions.",
        status="supported",
        evidence_refs=[f"{FIXTURE_PAPER_ID}#p0006"],
    )
    fabricated = AnalysisClaim(
        claim_id="c002",
        category="result",
        statement="The model reports 99.9% accuracy.",
        status="supported",
        evidence_refs=[f"{FIXTURE_PAPER_ID}#p0006"],
    )

    overreach_checks = collect_claim_verifications(
        [TEST_PAPER], [_analysis(claims=[overreach], details=[detail])], service
    )
    numeric_checks = collect_claim_verifications(
        [TEST_PAPER], [_analysis(claims=[fabricated], details=[detail])], service
    )

    assert overreach_checks[0].verdict == "unsupported"
    assert "超出" in overreach_checks[0].reason
    assert numeric_checks[0].verdict == "unsupported"
    assert "99.9" in numeric_checks[0].reason


async def test_analysis_resolves_only_supplied_anchors_and_keeps_late_evidence():
    paragraph = TEST_PARAGRAPHS[5]
    ref = f"{FIXTURE_PAPER_ID}#{paragraph.paragraph_id}"
    early = TEST_PARAGRAPHS[0]
    details = [
        {
            "paper_id": FIXTURE_PAPER_ID,
            "source_type": "fulltext",
            "paragraph_id": early.paragraph_id,
            "quote": word,
        }
        for word in early.text.split()[:11]
    ]
    payload = {
        "evidence_details": details,
        "claims": [
            {"statement": paragraph.text, "status": "supported", "evidence_refs": [ref]},
            {
                "statement": "Ablation study",
                "status": "supported",
                "evidence_refs": [f"{FIXTURE_PAPER_ID}#p0007"],
            },
        ],
    }
    model = HookedModel(hooks={"analyzer": lambda _: payload})
    analysis = await PaperAnalysisAgent(ModelGateway(model)).analyze(
        PLAN, TEST_PAPER, fulltext=[early, paragraph]
    )
    assert model.requests[0].payload["fulltext_paragraphs"][1]["anchor"] == ref
    assert len(analysis.evidence_details) == 12
    assert analysis.evidence_details[-1].quote == paragraph.text
    assert analysis.evidence_details[-1].page_start == 2
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    first, second = collect_claim_verifications([TEST_PAPER], [analysis], service)
    assert first.verdict == "needs_human_review"
    # The paragraph exists in the PDF, but was not supplied to the analyzer.
    assert second.verdict == "invalid_citation"


def test_shared_anchor_uses_all_quotes_without_overwriting_or_hiding_bad_ones():
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    first = EvidenceRef(
        paper_id=FIXTURE_PAPER_ID,
        source_type="fulltext",
        paragraph_id="p0006",
        quote="The model reports 93.5% accuracy",
    )
    second = first.model_copy(update={"quote": "0.91 F1 on the SmokeBench test split."})
    claim = AnalysisClaim(
        claim_id="c001",
        category="result",
        status="supported",
        statement="The model reports 93.5% accuracy and 0.91 F1.",
        evidence_refs=[first.anchor()],
    )
    for details in ([first, second], [second, first]):
        checks = collect_claim_verifications(
            [TEST_PAPER], [_analysis(details=details, claims=[claim])], service
        )
        assert checks[0].verdict == "needs_human_review"
    for update in ({"quote": "invented"}, {"section": "method"}, {"page_start": 9}):
        broken = first.model_copy(update=update)
        analysis = _analysis(details=[broken, second], claims=[claim])
        assert collect_claim_verifications([TEST_PAPER], [analysis], service)[0].verdict == (
            "invalid_citation"
        )


def test_number_in_abstract_never_rescues_wrong_paragraph_or_partial_numeric_match():
    paper = TEST_PAPER.model_copy(update={"abstract": "The accuracy gain is 3.5%."})
    service = build_fixture_fulltext()
    service.prepare([paper])
    claim = AnalysisClaim(
        claim_id="c001",
        category="result",
        status="supported",
        statement=paper.abstract,
        evidence_refs=[f"{paper.paper_id}#p0006"],
    )
    # p0006 contains 93.5%, not 3.5%.
    analysis = PaperAnalysisAgent._validate(
        {"claims": [claim.model_dump()]}, paper, had_fulltext=True, paragraphs=TEST_PARAGRAPHS
    )
    check = collect_claim_verifications([paper], [analysis], service)[0]
    assert check.verdict == "unsupported"
    assert "完整摘要" in check.reason
    assert check.unsupported_numbers == ["3.5"]
    merged = merge_verification(
        VerificationResult(passed=True, verification_summary="ok"),
        [],
        claim_verifications=[check],
        analyses=[analysis],
    )
    assert not merged.passed
    assert merged.issues[0].issue_type == "analysis_claim_unsupported_numeric"
    claim.evidence_refs = [paper.paper_id]
    corrected = PaperAnalysisAgent._validate(
        {"claims": [claim.model_dump()]}, paper, had_fulltext=True, paragraphs=TEST_PARAGRAPHS
    )
    assert corrected.evidence_details[0].source_type == "abstract"
    assert corrected.evidence_details[0].quote == paper.abstract
    assert collect_claim_verifications([paper], [corrected], service)[0].verdict == (
        "needs_human_review"
    )


async def test_reproduction_uses_cited_paragraphs_and_flags_incomplete_dimensions():
    ref = f"{FIXTURE_PAPER_ID}#p0007"
    raw = {
        "dimensions": [
            {
                "dimension": "workflow",
                "summary": "Ablation",
                "provenance": "paper",
                "evidence_refs": [ref],
            },
            {
                "dimension": "hardware",
                "summary": "GPU",
                "provenance": "paper",
                "evidence_refs": [f"{FIXTURE_PAPER_ID}#p9999"],
            },
        ],
        "evidence_refs": [FIXTURE_PAPER_ID, TEST_PAPER.pdf_url],
    }
    model = HookedModel(hooks={"reproduction": lambda _: raw})
    assessment = await ReproductionAgent(ModelGateway(model)).assess(
        PLAN, TEST_PAPER, fulltext=TEST_PARAGRAPHS
    )
    assert "comparison_controls" in model.requests[0].response_schema
    assert [detail.anchor() for detail in assessment.source_evidence] == [ref]
    service = build_fixture_fulltext()
    service.prepare([TEST_PAPER])
    issues = collect_deterministic_issues([TEST_PAPER], [], [assessment], service)
    assert any(issue.issue_type == "reproduction_dimensions_incomplete" for issue in issues)
    assert sum(issue.issue_type == "reproduction_unsupported_reference" for issue in issues) == 2


def test_conflicting_result_values_require_human_review():
    first = AnalysisClaim(
        claim_id="c001",
        category="result",
        statement="The model reports accuracy 93.5 on the test split.",
        status="supported",
        evidence_refs=[f"{FIXTURE_PAPER_ID}#p0006"],
    )
    second = AnalysisClaim(
        claim_id="c002",
        category="result",
        statement="The ablation reports accuracy 87.2 on the same split.",
        status="supported",
        evidence_refs=[f"{FIXTURE_PAPER_ID}#p0007"],
    )
    analysis = _analysis(
        claims=[first, second],
        details=[
            EvidenceRef(
                paper_id=FIXTURE_PAPER_ID,
                source_type="fulltext",
                paragraph_id="p0006",
                section="results",
                page_start=2,
                page_end=2,
                quote=TEST_PARAGRAPHS[5].text,
            ),
            EvidenceRef(
                paper_id=FIXTURE_PAPER_ID,
                source_type="fulltext",
                paragraph_id="p0007",
                section="results",
                page_start=2,
                page_end=2,
                quote=TEST_PARAGRAPHS[6].text,
            ),
        ],
    )

    issues = detect_claim_conflicts([analysis])
    assert [issue.issue_type for issue in issues] == ["analysis_claim_evidence_conflict"]
    assert "93.5" in issues[0].description and "87.2" in issues[0].description
    merged = merge_verification(
        VerificationResult(
            passed=True,
            issues=[],
            unsupported_claims=[],
            missing_evidence=[],
            retry_recommended=False,
            verification_summary="test",
            reviewed_paper_ids=[FIXTURE_PAPER_ID],
        ),
        issues,
        scope="fulltext",
        claim_verifications=collect_claim_verifications([TEST_PAPER], [analysis]),
        analyses=[analysis],
    )
    assert merged.passed is False
    assert any("不同数值" in item for item in merged.needs_human_review_claims)


async def test_reproduction_assessment_separates_known_and_unverified_information():
    gateway = ModelGateway(OfflineResearchModel(), max_calls=2)
    assessment = await ReproductionAgent(gateway).assess(PLAN, TEST_PAPER, fulltext=TEST_PARAGRAPHS)

    assert assessment.code_availability == "not_provided"
    assert assessment.code_access_status == "not_checked"
    assert len(assessment.dimensions) == 12
    assert assessment.unknowns
    assert any("代码" in risk or "数据" in risk for risk in assessment.reproduction_risks)
    hardware = next(item for item in assessment.dimensions if item.dimension == "hardware")
    resources = next(item for item in assessment.dimensions if item.dimension == "resources")
    assert hardware.provenance == "paper"
    assert resources.provenance == "estimated"
    assert "显存" in resources.summary


async def test_reproduction_estimates_are_not_verified_as_paper_facts():
    gateway = ModelGateway(OfflineResearchModel(), max_calls=2)
    assessment = await ReproductionAgent(gateway).assess(PLAN, TEST_PAPER, fulltext=TEST_PARAGRAPHS)
    assessment = assessment.model_copy(
        update={
            "dimensions": [
                ReproductionItem(
                    dimension="resources",
                    summary="Estimated 8 hours on one GPU.",
                    provenance="estimated",
                    evidence_refs=[FIXTURE_PAPER_ID],
                )
            ]
        }
    )
    issues = collect_deterministic_issues([TEST_PAPER], [], [assessment])
    assert not any(issue.issue_type == "reproduction_unsupported_numeric_claim" for issue in issues)
    report = render_report(
        {
            "status": "report_ready",
            "papers": [TEST_PAPER.model_dump(mode="json")],
            "paper_analyses": [],
            "reproduction_assessments": [assessment.model_dump(mode="json")],
            "research_plan": PLAN.model_dump(mode="json"),
        }
    )
    assert "估计（非事实）" in report


async def test_malformed_model_output_degrades_to_diagnostic_deterministic_result():
    model = HookedModel(fail_roles={"verifier": ModelOutputError("bad verifier json")})
    result = await run_research(
        "请分析烟雾检测论文并评估复现难度",
        model=model,
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )

    assert result.status == "report_ready_with_issues"
    assert "model_output_parse" in {error["category"] for error in result.errors}
    assert any(item["node"] == "verify_evidence" for item in result.trace)
    assert "降级" in result.state["verification_result"]["verification_summary"]


async def test_analysis_node_error_is_retained_in_trace():
    model = HookedModel(fail_roles={"analyzer": ModelOutputError("analysis schema failed")})
    result = await run_research(
        "请分析烟雾检测论文并评估复现难度",
        model=model,
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )

    error = next(error for error in result.errors if error["node"] == "analyze_papers")
    assert error["category"] == "model_output_parse"
    assert "analysis schema failed" in error["message"]
    assert result.state["reproduction_assessments"]


async def test_malformed_verifier_payload_never_defaults_to_passed():
    model = HookedModel(
        hooks={
            "verifier": lambda request: {
                "passed": "yes",
                "issues": "not-a-list",
                "claim_verifications": "not-a-list",
                "verification_summary": None,
            }
        }
    )
    result = await run_research(
        "How does temporal attention affect smoke detection?",
        model=model,
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )

    verification = result.state["verification_result"]
    assert verification["passed"] is False
    assert "模型复核未提供摘要" in verification["verification_summary"]
    assert verification["claim_verifications"]
    assert verification["needs_human_review_claims"]


async def test_stage5_end_to_end_outputs_markdown_and_json(tmp_path, monkeypatch):
    async def boom(*args, **kwargs):
        raise AssertionError("阶段五离线测试不应访问网络")

    monkeypatch.setattr(httpx.AsyncClient, "request", boom)
    monkeypatch.setattr(httpx.AsyncClient, "send", boom)
    monkeypatch.setattr(httpx.Client, "request", lambda *args, **kwargs: boom())

    result = await run_research(
        "How does temporal attention affect smoke detection?",
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
    )
    report_path = tmp_path / "stage5-fixture-report.md"
    json_path = tmp_path / "stage5-fixture-result.json"
    report_path.write_text(result.report_markdown, encoding="utf-8")
    json_path.write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    report = report_path.read_text(encoding="utf-8")
    assert "[TEST FIXTURE ONLY]" in report
    assert "结论级证据状态" in report
    assert "研究背景" in report
    assert "研究方法" in report
    assert "消融实验" in report
    assert "尚未回答的问题" in report
    assert "引用核验计数" in report
    assert "需人工复核的结论" in report
    assert "仅验证 ResearchPilot 的工程流程" in report
    assert "估计（非事实）" in report
    assert "尚未核实" in report
    assert payload["state"]["paper_analyses"][0]["claims"]
    assert any(
        finding["claim"]["category"] == "method"
        for finding in payload["state"]["findings"]["papers"][0]["claims"]
    )
    assert payload["state"]["verification_result"]["claim_verifications"]
    assert not any(marker in report for marker in ("sk-", "Authorization", "Bearer"))
    assert not any(name.startswith("RESEARCHPILOT_") for name in os.environ)
