"""A8-A11：分析/复现 Agent 的结构校验与证据约束。"""

from __future__ import annotations

import pytest

from research_helpers import HookedModel
from researchpilot.agents.analyzers import PaperAnalysisAgent
from researchpilot.agents.model import (
    AgentRole,
    ModelGateway,
    ModelOutputError,
)
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.agents.verifier import (
    EvidenceVerifier,
    collect_deterministic_issues,
    merge_verification,
)
from researchpilot.schemas import (
    Paper,
    PaperAnalysis,
    ReproductionAssessment,
    ResearchPlan,
    VerificationIssue,
    VerificationResult,
)

PLAN = ResearchPlan(
    research_question="比较烟雾检测方法",
    topic="烟雾检测",
    year_from=2024,
    year_to=2026,
    research_goals=["比较方法"],
    search_queries=["smoke detection"],
)

PAPER = Paper(
    paper_id="p1",
    title="Smoke Detection with CNN",
    year=2024,
    abstract=(
        "We propose a CNN for smoke detection. On the SmokeBench dataset we report "
        "94.2% accuracy. A limitation is sensitivity to night lighting."
    ),
    keywords=["smoke", "cnn"],
    source_url="https://example.invalid/mock-papers/p1",
    code_url=None,
)

THIN_PAPER = Paper(
    paper_id="p2",
    title="A Smoke Study",
    year=2025,
    abstract="This short abstract only describes motivation.",
    source_url="https://example.invalid/mock-papers/p2",
)


def _analysis(paper: Paper, **overrides) -> PaperAnalysis:
    data = {
        "paper_id": paper.paper_id,
        "research_problem": "smoke detection",
        "method": "CNN",
        "claimed_contributions": ["a CNN"],
        "experimental_evidence": ["94.2% accuracy on SmokeBench"],
        "limitations": ["night lighting"],
        "evidence_refs": [paper.paper_id],
        "confidence": 0.6,
    }
    data.update(overrides)
    return PaperAnalysis(**data)


def _assessment(paper: Paper, **overrides) -> ReproductionAssessment:
    data = {
        "paper_id": paper.paper_id,
        "code_availability": "not_provided",
        "dataset_availability": "unknown",
        "compute_requirements": "unknown",
        "estimated_difficulty": "medium",
        "reproduction_risks": ["no code"],
        "recommendation": "try later",
        "evidence_refs": [paper.paper_id],
    }
    data.update(overrides)
    return ReproductionAssessment(**data)


async def test_analysis_agent_returns_valid_structure():
    gateway = ModelGateway(OfflineResearchModel(), max_calls=4)
    analysis = await PaperAnalysisAgent(gateway).analyze(PLAN, PAPER)
    assert analysis.paper_id == PAPER.paper_id
    assert analysis.evidence_refs
    assert 0.0 <= analysis.confidence <= 1.0
    assert "校准" in analysis.confidence_note


async def test_analysis_agent_pins_paper_id_to_the_requested_paper():
    model = HookedModel(
        hooks={
            "analyzer": lambda request: {
                "paper_id": "wrong-id",
                "research_problem": "p",
                "method": "m",
                "claimed_contributions": [],
                "experimental_evidence": [],
                "limitations": [],
                "evidence_refs": [PAPER.paper_id],
                "confidence": 0.4,
            }
        }
    )
    gateway = ModelGateway(model, max_calls=2)
    analysis = await PaperAnalysisAgent(gateway).analyze(PLAN, PAPER)
    assert analysis.paper_id == PAPER.paper_id


async def test_analysis_marks_missing_evidence_instead_of_inventing():
    gateway = ModelGateway(OfflineResearchModel(), max_calls=4)
    analysis = await PaperAnalysisAgent(gateway).analyze(PLAN, THIN_PAPER)
    assert analysis.experimental_evidence == ["未提供（摘要中未说明实验设置或结果）"]
    assert analysis.limitations == ["未在摘要中明确说明"]


async def test_analysis_propagates_parse_errors():
    model = HookedModel(hooks={"analyzer": lambda request: ModelOutputError("bad json")})
    gateway = ModelGateway(model, max_calls=2)
    with pytest.raises(ModelOutputError):
        await PaperAnalysisAgent(gateway).analyze(PLAN, PAPER)


async def test_reproduction_agent_returns_valid_structure():
    from researchpilot.agents.analyzers import ReproductionAgent

    gateway = ModelGateway(OfflineResearchModel(), max_calls=4)
    assessment = await ReproductionAgent(gateway).assess(PLAN, PAPER)
    assert assessment.paper_id == PAPER.paper_id
    assert assessment.code_availability == "not_provided"
    assert assessment.evidence_refs


async def test_reproduction_does_not_invent_compute_requirements():
    from researchpilot.agents.analyzers import ReproductionAgent

    gateway = ModelGateway(OfflineResearchModel(), max_calls=4)
    assessment = await ReproductionAgent(gateway).assess(PLAN, THIN_PAPER)
    assert assessment.compute_requirements == "unknown"


def test_deterministic_verification_passes_for_consistent_results():
    issues = collect_deterministic_issues([PAPER], [_analysis(PAPER)], [_assessment(PAPER)])
    assert issues == []


def test_deterministic_verification_flags_fabricated_number():
    analysis = _analysis(PAPER, experimental_evidence=["99.9% accuracy on SmokeBench"])
    issues = collect_deterministic_issues([PAPER], [analysis], [_assessment(PAPER)])
    assert any(issue.issue_type == "analysis_unsupported_numeric_claim" for issue in issues)
    assert all(issue.requires_rework for issue in issues)


def test_deterministic_verification_flags_missing_analysis():
    issues = collect_deterministic_issues([PAPER], [], [_assessment(PAPER)])
    assert [issue.issue_type for issue in issues] == ["analysis_missing"]


def test_deterministic_verification_flags_unsupported_code_claim():
    assessment = _assessment(PAPER, code_availability="available")
    issues = collect_deterministic_issues([PAPER], [_analysis(PAPER)], [assessment])
    assert any(issue.issue_type == "reproduction_unsupported_code_claim" for issue in issues)


def test_deterministic_verification_flags_reference_outside_material():
    analysis = _analysis(PAPER, evidence_refs=["https://arxiv.org/abs/0000.0000"])
    issues = collect_deterministic_issues([PAPER], [analysis], [_assessment(PAPER)])
    assert any(issue.issue_type == "analysis_unsupported_reference" for issue in issues)


def test_model_agreement_cannot_override_high_severity_findings():
    """即使核验模型说 passed，确定性高危问题仍然否决。"""
    model_result = VerificationResult(
        passed=True,
        issues=[],
        unsupported_claims=[],
        missing_evidence=[],
        retry_recommended=False,
        verification_summary="agents agree",
        reviewed_paper_ids=[PAPER.paper_id],
    )
    deterministic = [
        VerificationIssue(
            issue_type="analysis_unsupported_numeric_claim",
            paper_id=PAPER.paper_id,
            description="fabricated 99.9",
            severity="high",
            requires_rework=True,
            source="deterministic",
        )
    ]
    merged = merge_verification(model_result, deterministic)
    assert merged.passed is False
    assert merged.retry_recommended is True
    assert merged.scope == "abstract_only"


async def test_verifier_requests_abstract_only_scope():
    model = HookedModel()
    gateway = ModelGateway(model, max_calls=2)
    result = await EvidenceVerifier(gateway).verify(
        plan=PLAN.model_dump(mode="json"),
        papers=[PAPER],
        analyses=[_analysis(PAPER)],
        assessments=[_assessment(PAPER)],
    )
    request = model.requests[-1]
    assert request.role == AgentRole.VERIFIER
    assert request.payload["verification_scope"] == "abstract_only"
    assert result.scope == "abstract_only"


async def test_verifier_truncates_long_warning_lists_to_schema_limit():
    model = HookedModel(
        hooks={
            "verifier": lambda request: {
                "passed": False,
                "issues": [],
                "unsupported_claims": [f"unsupported-{index}" for index in range(23)],
                "missing_evidence": [f"missing-{index}" for index in range(23)],
                "retry_recommended": False,
                "verification_summary": "long list fixture",
                "reviewed_paper_ids": [PAPER.paper_id],
            }
        }
    )
    gateway = ModelGateway(model, max_calls=2)
    result = await EvidenceVerifier(gateway).verify(
        plan=PLAN.model_dump(mode="json"),
        papers=[PAPER],
        analyses=[_analysis(PAPER)],
        assessments=[_assessment(PAPER)],
    )

    assert len(result.unsupported_claims) == 20
    assert len(result.missing_evidence) == 20


def test_deterministic_only_fallback_still_reports_issues():
    result = EvidenceVerifier.deterministic_only([PAPER], [], [], reason="model_output_parse")
    assert result.passed is False
    assert "降级" in result.verification_summary


def test_malformed_analysis_payload_is_repaired_not_crashed():
    """有限修复优先于崩溃：空文本、错类型、越界置信度都会被规范化。"""
    analysis = PaperAnalysisAgent._validate(
        {
            "paper_id": "p1",
            "research_problem": "",
            "method": "",
            "claimed_contributions": "not-a-list",
            "experimental_evidence": None,
            "limitations": None,
            "evidence_refs": None,
            "confidence": 5,
        },
        PAPER,
    )
    assert analysis.paper_id == PAPER.paper_id
    assert analysis.research_problem
    assert analysis.experimental_evidence
    assert analysis.confidence == 1.0
