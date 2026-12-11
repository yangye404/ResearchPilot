"""VerificationResult 容量与汇总去重回归测试。"""

from __future__ import annotations

from researchpilot.agents.verifier import merge_verification
from researchpilot.report import render_report
from researchpilot.schemas import ClaimVerification, VerificationIssue, VerificationResult


def _issue(
    index: int,
    *,
    description: str | None = None,
    source: str = "deterministic",
    severity: str = "medium",
) -> VerificationIssue:
    return VerificationIssue(
        issue_type=f"test_issue_{index}",
        paper_id="p1",
        description=description or f"验证问题 {index}",
        severity=severity,
        requires_rework=severity == "high",
        source=source,
    )


def _model_result(
    *,
    issues: list[VerificationIssue] | None = None,
    claim_verifications: list[ClaimVerification] | None = None,
) -> VerificationResult:
    return VerificationResult(
        passed=False,
        issues=list(issues or []),
        verification_summary="回归测试",
        reviewed_paper_ids=["p1"],
        claim_verifications=list(claim_verifications or []),
    )


def test_verification_result_accepts_46_issues():
    result = VerificationResult(
        passed=False,
        issues=[_issue(index) for index in range(46)],
        verification_summary="46 issues",
    )

    assert len(result.issues) == 46
    assert result.issues[-1].description == "验证问题 45"


def test_verification_result_accepts_37_human_review_claims():
    result = VerificationResult(
        passed=False,
        verification_summary="37 review claims",
        needs_human_review_claims=[f"p1:c{index} 需要复核" for index in range(37)],
    )

    assert len(result.needs_human_review_claims) == 37
    assert result.needs_human_review_claims[-1] == "p1:c36 需要复核"


def test_duplicate_issues_are_deduplicated_without_losing_metadata():
    deterministic = _issue(
        1,
        description="p1#p0001 的摘录无法定位",
        source="deterministic",
        severity="high",
    )

    merged = merge_verification(
        _model_result(),
        [deterministic, deterministic],
    )

    assert len(merged.issues) == 1
    assert merged.issues[0].source == "deterministic"
    assert merged.issues[0].severity == "high"
    assert merged.issues[0].requires_rework is True
    assert merged.issues[0].paper_id == "p1"
    assert merged.issues[0].description == "p1#p0001 的摘录无法定位"


def test_similar_issues_from_different_sources_are_not_merged():
    shared_prefix = "同一证据锚点存在待核查内容：" * 8
    deterministic = _issue(
        1,
        description=f"{shared_prefix}数值 93.5 无法定位",
        source="deterministic",
    )
    model_issue = _issue(
        1,
        description=f"{shared_prefix}结论措辞超出摘要范围",
        source="model",
    )

    merged = merge_verification(_model_result(issues=[model_issue]), [deterministic])

    assert [issue.source for issue in merged.issues] == ["deterministic", "model"]
    assert [issue.description for issue in merged.issues] == [
        deterministic.description,
        model_issue.description,
    ]


def test_duplicate_claim_verifications_produce_one_human_review_entry():
    claim = ClaimVerification(
        paper_id="p1",
        claim_id="c1",
        statement="结果只能作推断性解读",
        verdict="needs_human_review",
        reason="引用可定位，但语义支持仍需人工确认",
        evidence_refs=["p1#p0001"],
        source="model",
    )

    merged = merge_verification(
        _model_result(claim_verifications=[claim, claim]),
        [],
    )

    assert len(merged.claim_verifications) == 1
    assert len(merged.issues) == 1
    assert merged.needs_human_review_claims == ["p1:c1 引用可定位，但语义支持仍需人工确认"]
    assert merged.claim_verifications[0].evidence_refs == ["p1#p0001"]


def test_report_rendering_accepts_large_verification_result():
    result = VerificationResult(
        passed=False,
        issues=[_issue(index) for index in range(46)],
        verification_summary="long report fixture",
        needs_human_review_claims=[f"p1:c{index} 需要复核" for index in range(37)],
    )

    report = render_report(
        {
            "status": "report_ready_with_issues",
            "verification_result": result.model_dump(mode="json"),
        }
    )

    assert "# ResearchPilot 研究报告" in report
    assert "**问题清单**" in report
    assert "验证问题 0" in report
    assert "p1:c0 需要复核" in report
