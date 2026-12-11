"""Shared result for report rendering, the workbench, and JSON consumers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, ValidationError

from researchpilot.schemas import (
    AnalysisClaim,
    CitationVerification,
    ClaimVerification,
    EvidenceRef,
    VerificationResult,
)

CLAIM_CATEGORY_LABELS = {
    "background": "研究背景",
    "problem": "研究问题",
    "prior_limitation": "已有方法不足",
    "innovation": "核心创新",
    "method": "研究方法",
    "architecture": "架构与信息流",
    "dataset": "数据集",
    "experiment_setup": "实验设置",
    "metric": "评价指标",
    "result": "主要结果",
    "ablation": "消融实验",
    "limitation": "局限性",
    "unanswered": "尚未回答的问题",
    "other": "其他",
}
CLAIM_STATUS_LABELS = {
    "supported": "原文直接支持",
    "inferred": "原文基础上的推断",
    "unknown": "现有材料无法确定",
}
CLAIM_VERDICT_LABELS = {
    "verified": "机器核验通过",
    "invalid_citation": "引用无效",
    "mismatched": "结论与引用不匹配",
    "insufficient_evidence": "证据不足",
    "unsupported": "超出证据范围",
    "needs_human_review": "需要人工复核",
    "acknowledged_unknown": "明确标记为未知",
}
CITATION_VERDICT_LABELS = {
    "verified": "机器核验通过",
    "invalid": "未通过：引用无效",
    "mismatched": "未通过：引用不一致",
    "needs_review": "需人工复核",
}
EVIDENCE_SOURCE_LABELS = {
    "fulltext": "全文段落",
    "abstract": "摘要",
    "metadata": "题录",
    "external": "外部来源",
    "inference": "模型推断",
}
PENDING_VERDICT_LABEL = "待核验"


class ClaimFinding(BaseModel):
    claim: AnalysisClaim
    verification: ClaimVerification | None = None


class EvidenceFinding(BaseModel):
    anchor: str
    reference: EvidenceRef | None = None
    verification: CitationVerification | None = None


class PaperFindings(BaseModel):
    paper_id: str
    claims: list[ClaimFinding] = Field(default_factory=list)
    evidence: list[EvidenceFinding] = Field(default_factory=list)


class ResearchFindings(BaseModel):
    schema_version: Literal[1] = 1
    papers: list[PaperFindings] = Field(default_factory=list)
    verification: VerificationResult | None = None


Model = TypeVar("Model", bound=BaseModel)


def _parse_record(model: type[Model], value: Any) -> Model | None:
    try:
        return model.model_validate(value)
    except ValidationError:
        # Older results may contain incomplete records. They carry no verified verdict.
        return None


def build_findings(state: Mapping[str, Any]) -> ResearchFindings:
    """Link displayed conclusions and citations to the final verification records."""
    verification = _parse_record(VerificationResult, state.get("verification_result"))
    claim_checks = {}
    citation_checks = {}
    if verification is not None:
        claim_checks = {
            (check.paper_id, check.claim_id, check.statement): check
            for check in verification.claim_verifications
        }
        for check in (
            *verification.invalid_citations,
            *verification.mismatched_citations,
            *verification.needs_review_citations,
            *verification.verified_citations,
        ):
            # Use the strictest record when more than one excerpt cites the same anchor.
            citation_checks.setdefault((check.paper_id, check.anchor), check)

    analyses = {
        item["paper_id"]: item
        for item in state.get("paper_analyses") or []
        if isinstance(item, dict) and isinstance(item.get("paper_id"), str)
    }
    assessments = {
        item["paper_id"]: item
        for item in state.get("reproduction_assessments") or []
        if isinstance(item, dict) and isinstance(item.get("paper_id"), str)
    }
    papers: list[PaperFindings] = []
    for paper_id in dict.fromkeys([*analyses, *assessments]):
        analysis = analyses.get(paper_id, {})
        assessment = assessments.get(paper_id, {})
        claims = []
        for item in analysis.get("claims") or []:
            claim = _parse_record(AnalysisClaim, item)
            if claim is None:
                continue
            check = claim_checks.get((paper_id, claim.claim_id, claim.statement))
            if check is not None and set(check.evidence_refs) != set(claim.evidence_refs):
                check = None
            claims.append(ClaimFinding(claim=claim, verification=check))

        evidence = []
        anchors = set()
        seen_references = set()
        references = [
            *(analysis.get("evidence_details") or []),
            *(assessment.get("source_evidence") or []),
        ]
        for item in references:
            reference = _parse_record(EvidenceRef, item)
            if reference is None:
                continue
            identity = reference.model_dump_json()
            if identity in seen_references:
                continue
            seen_references.add(identity)
            anchor = reference.anchor()
            evidence.append(
                EvidenceFinding(
                    anchor=anchor,
                    reference=reference,
                    verification=citation_checks.get((reference.paper_id, anchor)),
                )
            )
            anchors.add(anchor)

        cited_anchors = [
            *(analysis.get("evidence_refs") or []),
            *(assessment.get("evidence_refs") or []),
            *(anchor for finding in claims for anchor in finding.claim.evidence_refs),
            *(
                anchor
                for dimension in assessment.get("dimensions") or []
                if isinstance(dimension, dict)
                for anchor in dimension.get("evidence_refs") or []
            ),
        ]
        for anchor in cited_anchors:
            if isinstance(anchor, str) and anchor and anchor not in anchors:
                evidence.append(
                    EvidenceFinding(
                        anchor=anchor,
                        verification=citation_checks.get((paper_id, anchor)),
                    )
                )
                anchors.add(anchor)
        papers.append(PaperFindings(paper_id=paper_id, claims=claims, evidence=evidence))

    return ResearchFindings(papers=papers, verification=verification)


def read_findings(state: Mapping[str, Any]) -> ResearchFindings:
    """Read the persisted result or project the same view from older JSON."""
    stored = state.get("findings")
    return build_findings(state) if stored is None else ResearchFindings.model_validate(stored)
