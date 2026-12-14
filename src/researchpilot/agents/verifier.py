"""Evidence Verification Agent。

核验分两层：

* 确定性检查处理可机械判定的事实（论文/段落是否存在、页码与章节是否一致、
  摘录是否逐字来自对应材料、数值是否出现在被引证据中）；
* 模型复核判断结论与证据是否具有合理的语义关联、是否过度概括或相互冲突。

最终判定不会把模型自述的 ``passed`` 当真：高危确定性问题和未达到语义支持的
结论会重新否决通过状态。字符串匹配成功也只说明引用可定位，不等同于语义支持。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, get_args

from pydantic import ValidationError

from researchpilot.agents.model import AgentRole, ModelGateway, ModelRequest
from researchpilot.documents.evidence import quote_matches
from researchpilot.documents.service import FullTextService
from researchpilot.retrieval import tokenize
from researchpilot.schemas import (
    AnalysisClaim,
    CitationVerification,
    ClaimVerdict,
    ClaimVerification,
    EvidenceRef,
    Paper,
    PaperAnalysis,
    ReproductionAssessment,
    ReproductionDimension,
    VerificationIssue,
    VerificationResult,
)

VERIFICATION_SCHEMA = """{
  "passed": true,
  "issues": [{
    "issue_type": "string",
    "paper_id": "string or null",
    "description": "string",
    "severity": "low | medium | high",
    "requires_rework": true
  }],
  "unsupported_claims": ["string"],
  "missing_evidence": ["string"],
  "retry_recommended": false,
  "verification_summary": "string",
  "scope": "abstract_only | fulltext | mixed",
  "reviewed_paper_ids": ["string"],
  "claim_verifications": [{
    "paper_id": "string",
    "claim_id": "string",
    "statement": "string",
    "verdict": "VERDICT",
    "reason": "string",
    "evidence_refs": ["string"]
  }]
}""".replace("VERDICT", " | ".join(get_args(ClaimVerdict)))

VERIFIER_INSTRUCTION = (
    "You verify whether the supplied analyses and reproduction assessments are supported "
    "by the supplied paper titles, abstracts and (when present) extracted full-text evidence. "
    "You have NO web access and did NOT read the original layout or figures. "
    "Never claim to have checked a website, a figure or a table you were not given. "
    "If verification_scope is 'abstract_only', do not imply full-text verification. "
    "Agreement between agents is NOT evidence; only the supplied material counts. "
    "Return exactly one claim_verifications entry per claim with the original paper_id "
    "and claim_id. A bare paper_id cites paper.abstract, not a partial PDF abstract. "
    "For paragraph anchors use only matching evidence_details, considering all excerpts "
    "for that anchor. Check numbers and context against the cited sources only. "
    "Distinguish the authors' reported results from independent validation of them. "
    "Never overturn deterministic_claim_failures. "
    "Check every supplied claim. A citation that is locatable is not automatically semantic "
    "support: set verdict='verified' only when the cited text directly entails the claim. "
    "Use 'inferred' claims as needs_human_review unless the supplied evidence states them; "
    "use 'acknowledged_unknown' for claims explicitly marked unknown. "
    "Flag numbers that are absent from the cited evidence, scope overreach, and conflicts "
    "between claims or citations. Do not repeat issues already listed in "
    "deterministic_issues. Set scope to the supplied verification_scope."
)

_NUMBER = re.compile(r"(?<![a-zA-Z0-9_.])\d+(?:\.\d+)?(?![a-zA-Z0-9_]|\.\d)")
_METRIC_NAME = (
    r"(accuracy|precision|recall|f1(?:-score)?|iou|fps|map|auc|bleu|rouge(?:-l)?|"
    r"psnr|ssim|wer|cer)"
)
_METRIC_AFTER = re.compile(
    rf"\b{_METRIC_NAME}\b\s*(?:=|:|is|of|was|were|reports?|reaches?|为|达到)?\s*"
    r"(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_METRIC_BEFORE = re.compile(
    rf"(\d+(?:\.\d+)?)\s*%?\s*\b{_METRIC_NAME}\b",
    re.IGNORECASE,
)
_COMPUTE_HINTS = ("gpu", "tpu", "vram", "training", "hours", "算力", "训练", "显卡", "显存", "小时")
_MISSING_COMPUTE_VALUES = {"", "unknown", "未提供", "未说明", "尚未确认"}
_OVERREACH_TERMS = (
    "all ",
    "always",
    "never",
    "prove",
    "state-of-the-art on all",
    "所有",
    "始终",
    "完全",
    "首次",
    "普遍适用",
    "证明",
)
_CONFIRMED_PROVENANCE = {"paper", "external_source"}


def _material_text(paper: Paper) -> str:
    return " ".join([paper.title, paper.abstract, " ".join(paper.keywords)]).lower()


def _paper_material(paper: Paper, fulltext: FullTextService | None) -> str:
    text = _material_text(paper)
    document = fulltext.document(paper.paper_id) if fulltext else None
    if document and document.usable:
        text += " " + " ".join(paragraph.text for paragraph in document.paragraphs)
    return text.lower()


def _allowed_refs(paper: Paper) -> set[str]:
    refs = {paper.paper_id}
    for value in (paper.source_url, paper.doi, paper.code_url):
        if value:
            refs.add(value)
    return refs


def _dedupe_issues(issues: Iterable[VerificationIssue]) -> list[VerificationIssue]:
    seen: set[tuple[str, str | None, str, str, bool, str]] = set()
    unique: list[VerificationIssue] = []
    for issue in issues:
        normalized_description = " ".join(issue.description.split()).casefold()
        key = (
            issue.issue_type,
            issue.paper_id,
            normalized_description,
            issue.severity,
            issue.requires_rework,
            issue.source,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(issue)
    return unique


def _dedupe_strings(values: Iterable[str], *, limit: int | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not value or value in seen:
            continue
        out.append(value)
        seen.add(value)
        if limit is not None and len(out) >= limit:
            break
    return out


def compute_scope(papers: Sequence[Paper], fulltext: FullTextService | None) -> str:
    if fulltext is None or not papers:
        return "abstract_only"
    usable = [
        paper
        for paper in papers
        if (document := fulltext.document(paper.paper_id)) and document.usable
    ]
    if not usable:
        return "abstract_only"
    return "fulltext" if len(usable) == len(papers) else "mixed"


def _citation_verification(
    ref: EvidenceRef,
    paper: Paper,
    fulltext: FullTextService | None,
) -> CitationVerification:
    if ref.paper_id != paper.paper_id:
        return CitationVerification(
            paper_id=ref.paper_id,
            anchor=ref.anchor(),
            paragraph_id=ref.paragraph_id,
            verdict="invalid",
            reason=f"引用论文 {ref.paper_id} 与当前论文 {paper.paper_id} 不一致",
        )

    if ref.source_type == "fulltext":
        paragraph = (
            fulltext.paragraph(paper.paper_id, ref.paragraph_id)
            if fulltext and ref.paragraph_id
            else None
        )
        if paragraph is None:
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=ref.paragraph_id,
                verdict="invalid",
                reason=f"引用了不存在的段落 {ref.paragraph_id or '<empty>'}",
            )
        if not ref.quote:
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=ref.paragraph_id,
                verdict="mismatched",
                reason="全文证据缺少原文摘录",
            )
        if not quote_matches(ref.quote, paragraph.text):
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=ref.paragraph_id,
                verdict="mismatched",
                reason="摘录无法在对应段落中找到",
            )
        if ref.section and ref.section != paragraph.section:
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=ref.paragraph_id,
                verdict="mismatched",
                reason=f"章节记录 {ref.section!r} 与段落实际章节 {paragraph.section!r} 不一致",
            )
        if (ref.page_start is not None and ref.page_start != paragraph.page_start) or (
            ref.page_end is not None and ref.page_end != paragraph.page_end
        ):
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=ref.paragraph_id,
                verdict="mismatched",
                reason=(
                    f"页码 {ref.page_start}-{ref.page_end} 与段落实际页码 "
                    f"{paragraph.page_start}-{paragraph.page_end} 不一致"
                ),
            )
        return CitationVerification(
            paper_id=paper.paper_id,
            anchor=ref.anchor(),
            paragraph_id=ref.paragraph_id,
            verdict="verified",
            reason="段落存在，章节/页码一致，摘录逐字可定位",
        )

    if ref.source_type == "abstract":
        if not ref.quote or not quote_matches(ref.quote, paper.abstract):
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                paragraph_id=None,
                verdict="mismatched",
                reason="摘要证据摘录无法在论文摘要中找到",
            )
        return CitationVerification(
            paper_id=paper.paper_id,
            anchor=ref.anchor(),
            paragraph_id=None,
            verdict="verified",
            reason="摘录逐字来自论文摘要；未核验全文",
        )

    if ref.source_type == "metadata":
        material = " ".join([paper.title, *paper.keywords])
        if ref.quote and quote_matches(ref.quote, material):
            return CitationVerification(
                paper_id=paper.paper_id,
                anchor=ref.anchor(),
                verdict="verified",
                reason="摘录来自题录或关键词字段",
            )
        return CitationVerification(
            paper_id=paper.paper_id,
            anchor=ref.anchor(),
            verdict="needs_review",
            reason="题录信息只能确认字段存在，无法支持研究结论",
        )

    if ref.source_type == "external":
        return CitationVerification(
            paper_id=paper.paper_id,
            anchor=ref.anchor(),
            verdict="needs_review",
            reason="外部来源链接未在离线流程中读取，不能确认内容",
        )

    return CitationVerification(
        paper_id=paper.paper_id,
        anchor=ref.anchor(),
        verdict="needs_review",
        reason="推断来源不能充当原文直接证据",
    )


def collect_citation_verifications(
    papers: Sequence[Paper],
    analyses: Sequence[PaperAnalysis],
    assessments: Sequence[ReproductionAssessment],
    fulltext: FullTextService | None = None,
) -> list[CitationVerification]:
    papers_by_id = {paper.paper_id: paper for paper in papers}
    checks: list[CitationVerification] = []
    for analysis in analyses:
        paper = papers_by_id.get(analysis.paper_id)
        if paper is None:
            continue
        checks.extend(
            _citation_verification(ref, paper, fulltext) for ref in analysis.evidence_details
        )
    for assessment in assessments:
        paper = papers_by_id.get(assessment.paper_id)
        if paper is None:
            continue
        checks.extend(
            _citation_verification(ref, paper, fulltext) for ref in assessment.source_evidence
        )
    return checks


def _evidence_text_for_claim(
    claim: AnalysisClaim,
    *,
    paper: Paper,
    analysis: PaperAnalysis,
    fulltext: FullTextService | None,
) -> tuple[str, list[str]]:
    details_by_anchor: dict[str, list[EvidenceRef]] = {}
    for detail in analysis.evidence_details:
        details_by_anchor.setdefault(detail.anchor(), []).append(detail)
    fragments: list[str] = []
    problems: list[str] = []
    for ref in claim.evidence_refs:
        if ref.startswith(f"{paper.paper_id}#"):
            details = details_by_anchor.get(ref)
            if not details:
                problems.append(f"缺少与 {ref} 对应的结构化证据")
                continue
            for detail in details:
                if (
                    analysis.analyzed_paragraph_ids
                    and detail.paragraph_id not in analysis.analyzed_paragraph_ids
                ):
                    problems.append(f"{ref} 不在本次分析提供的段落中")
                    continue
                check = _citation_verification(detail, paper, fulltext)
                if detail.source_type != "fulltext" or check.verdict != "verified":
                    problems.append(f"{ref} 的全文引用无效：{check.reason}")
                else:
                    fragments.append(detail.quote or "")
            continue

        if ref == paper.paper_id:
            for detail in details_by_anchor.get(ref, []):
                if detail.source_type == "abstract":
                    check = _citation_verification(detail, paper, fulltext)
                    if check.verdict != "verified":
                        problems.append(f"{ref} 的摘要引用无效：{check.reason}")
            fragments.append(paper.abstract or paper.title)
            continue
        if ref in {paper.source_url, paper.doi, paper.code_url}:
            problems.append(f"{ref} 只是来源链接，不能直接支持结论")
            continue

        problems.append(f"证据引用 {ref} 不存在于当前材料")
    return "\n".join(fragment for fragment in fragments if fragment), problems


def _lexical_overlap(statement: str, evidence: str) -> float:
    claim_terms = tokenize(statement)
    evidence_terms = tokenize(evidence)
    if not claim_terms or not evidence_terms:
        return 0.0
    return len(claim_terms & evidence_terms) / len(claim_terms)


def _claim_check(
    claim: AnalysisClaim,
    *,
    paper: Paper,
    analysis: PaperAnalysis,
    fulltext: FullTextService | None,
) -> ClaimVerification:
    if claim.status == "unknown":
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="acknowledged_unknown",
            reason="结论已明确标注为现有材料无法确定",
            evidence_refs=[],
        )
    if not claim.evidence_refs:
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="insufficient_evidence",
            reason="结论没有给出任何证据引用",
            evidence_refs=[],
        )

    evidence, problems = _evidence_text_for_claim(
        claim, paper=paper, analysis=analysis, fulltext=fulltext
    )
    if problems:
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="invalid_citation",
            reason="；".join(problems[:3]),
            evidence_refs=claim.evidence_refs,
        )
    if not evidence.strip():
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="insufficient_evidence",
            reason="引用没有提供可读取的原文内容",
            evidence_refs=claim.evidence_refs,
        )

    evidence_numbers = set(_NUMBER.findall(evidence))
    missing_numbers = [
        number for number in _NUMBER.findall(claim.statement) if number not in evidence_numbers
    ]
    if missing_numbers:
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="unsupported",
            unsupported_numbers=missing_numbers,
            reason=(
                f"数值 {missing_numbers[:3]} 未出现在被引证据中"
                + (
                    f"；请核对完整摘要（{paper.paper_id}）及其适用条件"
                    if set(missing_numbers) <= set(_NUMBER.findall(paper.abstract))
                    else ""
                )
            ),
            evidence_refs=claim.evidence_refs,
        )

    lowered_statement = claim.statement.lower()
    lowered_evidence = evidence.lower()
    overreach = [
        term
        for term in _OVERREACH_TERMS
        if term in lowered_statement and term not in lowered_evidence
    ]
    if overreach:
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="unsupported",
            reason=f"概括性措辞超出被引证据范围：{overreach[:3]}",
            evidence_refs=claim.evidence_refs,
        )

    overlap = _lexical_overlap(claim.statement, evidence)
    if overlap < 0.12:
        return ClaimVerification(
            paper_id=paper.paper_id,
            claim_id=claim.claim_id,
            statement=claim.statement,
            verdict="needs_human_review",
            reason=f"结论与引用词项重合度较低（{overlap:.2f}），需要语义复核",
            evidence_refs=claim.evidence_refs,
        )

    return ClaimVerification(
        paper_id=paper.paper_id,
        claim_id=claim.claim_id,
        statement=claim.statement,
        verdict="needs_human_review",
        reason="引用可定位；字符串匹配本身不证明语义支持，等待模型复核",
        evidence_refs=claim.evidence_refs,
    )


def collect_claim_verifications(
    papers: Sequence[Paper],
    analyses: Sequence[PaperAnalysis],
    fulltext: FullTextService | None = None,
) -> list[ClaimVerification]:
    papers_by_id = {paper.paper_id: paper for paper in papers}
    checks: list[ClaimVerification] = []
    for analysis in analyses:
        paper = papers_by_id.get(analysis.paper_id)
        if paper is None:
            continue
        checks.extend(
            _claim_check(
                claim,
                paper=paper,
                analysis=analysis,
                fulltext=fulltext,
            )
            for claim in analysis.claims
        )
    return checks


def detect_claim_conflicts(analyses: Sequence[PaperAnalysis]) -> list[VerificationIssue]:
    """保守检测同一论文中同指标出现不同数值的情况。

    这类问题通常还需要结合数据集与数据划分人工判断，因此标记为需复核，
    而不是直接断言论文自相矛盾。
    """
    issues: list[VerificationIssue] = []
    for analysis in analyses:
        values: dict[str, set[str]] = {}
        statements = (
            [claim.statement for claim in analysis.claims if claim.category == "result"]
            if analysis.claims
            else list(analysis.main_results or analysis.experimental_evidence)
        )
        for statement in statements:
            values_found = [
                *_METRIC_AFTER.findall(statement),
                *[(metric, value) for value, metric in _METRIC_BEFORE.findall(statement)],
            ]
            for metric, value in values_found:
                values.setdefault(metric.lower(), set()).add(value)
        conflicts = {metric: sorted(items) for metric, items in values.items() if len(items) > 1}
        if conflicts:
            rendered = "；".join(f"{metric}={items}" for metric, items in conflicts.items())
            issues.append(
                VerificationIssue(
                    issue_type="analysis_claim_evidence_conflict",
                    paper_id=analysis.paper_id,
                    description=f"同一指标出现不同数值，需核对数据集与数据划分：{rendered}",
                    severity="medium",
                    requires_rework=False,
                    source="deterministic",
                )
            )
    return issues


def _evidence_detail_issues(
    refs: Sequence[EvidenceRef],
    paper: Paper,
    fulltext: FullTextService | None,
) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    for ref in refs:
        check = _citation_verification(ref, paper, fulltext)
        if check.verdict == "verified":
            continue
        if ref.source_type == "fulltext" and check.verdict == "invalid":
            issue_type = "fulltext_paragraph_missing"
        elif ref.source_type == "fulltext" and check.verdict == "mismatched":
            if check.reason == "全文证据缺少原文摘录":
                issue_type = "fulltext_quote_empty"
            elif "摘录" in check.reason:
                issue_type = "fulltext_quote_mismatch"
            else:
                issue_type = "fulltext_metadata_mismatch"
        elif ref.source_type == "abstract" and check.verdict == "mismatched":
            issue_type = "abstract_quote_mismatch"
        elif check.verdict == "invalid":
            issue_type = "analysis_evidence_reference_invalid"
        elif check.verdict == "mismatched":
            issue_type = "analysis_evidence_quote_mismatch"
        else:
            issue_type = "analysis_evidence_needs_review"
        issues.append(
            VerificationIssue(
                issue_type=issue_type,
                paper_id=paper.paper_id,
                description=f"{check.anchor}：{check.reason}",
                severity="high" if check.verdict in {"invalid", "mismatched"} else "medium",
                requires_rework=check.verdict in {"invalid", "mismatched"},
                source="deterministic",
            )
        )
    return issues


def _reproduction_issues(
    paper: Paper,
    assessment: ReproductionAssessment,
    fulltext: FullTextService | None,
) -> list[VerificationIssue]:
    issues: list[VerificationIssue] = []
    allowed = _allowed_refs(paper)
    refs = set(assessment.evidence_refs)
    if not refs:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_missing_evidence",
                paper_id=paper.paper_id,
                description=f"{paper.title} 的复现评估没有任何 evidence_refs",
                severity="medium",
                requires_rework=True,
                source="deterministic",
            )
        )
    elif refs - allowed:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unsupported_reference",
                paper_id=paper.paper_id,
                description=(
                    f"复现评估顶层引用无效：{sorted(refs - allowed)[:2]}。"
                    f"请使用论文 ID {paper.paper_id}，将具体段落锚点放在对应维度中。"
                )[:1000],
                severity="high",
                requires_rework=True,
                source="deterministic",
            )
        )

    if assessment.code_availability == "available" and not paper.code_url:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unsupported_code_claim",
                paper_id=paper.paper_id,
                description=f"{paper.title} 声称代码可用，但元数据中没有任何 code_url",
                severity="high",
                requires_rework=True,
                source="deterministic",
            )
        )
    if assessment.code_access_status in {"reachable", "unreachable"}:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unverified_code_access",
                paper_id=paper.paper_id,
                description=f"{paper.title} 标记了代码可访问性，但本流程没有读取外部仓库",
                severity="high",
                requires_rework=True,
                source="deterministic",
            )
        )
    if assessment.dataset_access_status in {"available", "requires_request", "restricted"}:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unverified_dataset_access",
                paper_id=paper.paper_id,
                description=(f"{paper.title} 标记了数据集访问状态，但本流程没有读取数据集页面"),
                severity="medium",
                requires_rework=True,
                source="deterministic",
            )
        )

    material = _paper_material(paper, fulltext)
    if assessment.license_status == "stated" and not any(
        marker in material for marker in ("license", "licence", "许可")
    ):
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unsupported_license_claim",
                paper_id=paper.paper_id,
                description=f"{paper.title} 声称许可已明确，但可用材料中没有许可信息",
                severity="high",
                requires_rework=True,
                source="deterministic",
            )
        )
    compute = assessment.compute_requirements.strip().lower()
    if compute not in _MISSING_COMPUTE_VALUES and not any(
        hint in material for hint in _COMPUTE_HINTS
    ):
        issues.append(
            VerificationIssue(
                issue_type="reproduction_unsupported_compute_claim",
                paper_id=paper.paper_id,
                description=f"{paper.title} 的算力需求未在可用材料中出现",
                severity="medium",
                requires_rework=True,
                source="deterministic",
            )
        )

    dimensions = {item.dimension for item in assessment.dimensions}
    required = set(get_args(ReproductionDimension))
    if dimensions and required - dimensions:
        issues.append(
            VerificationIssue(
                issue_type="reproduction_dimensions_incomplete",
                paper_id=paper.paper_id,
                description="复现评估缺少维度：" + "、".join(sorted(required - dimensions)),
                severity="medium",
                requires_rework=True,
                source="deterministic",
            )
        )

    anchors = {ref.anchor() for ref in assessment.source_evidence if ref.source_type == "fulltext"}
    for item in assessment.dimensions:
        invalid = set(item.evidence_refs) - allowed - anchors
        if invalid:
            issues.append(
                VerificationIssue(
                    issue_type="reproduction_unsupported_reference",
                    paper_id=paper.paper_id,
                    description=f"维度 {item.dimension} 的引用缺少对应材料：{sorted(invalid)[:2]}"[
                        :1000
                    ],
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        if item.provenance in _CONFIRMED_PROVENANCE and not item.evidence_refs:
            issues.append(
                VerificationIssue(
                    issue_type="reproduction_confirmed_without_evidence",
                    paper_id=paper.paper_id,
                    description=f"维度 {item.dimension} 标记为 {item.provenance}，但没有证据引用",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        if item.provenance == "paper":
            missing = [number for number in _NUMBER.findall(item.summary) if number not in material]
            if missing:
                issues.append(
                    VerificationIssue(
                        issue_type="reproduction_unsupported_numeric_claim",
                        paper_id=paper.paper_id,
                        description=(
                            f"维度 {item.dimension} 的数值 {missing[:3]} 未出现在论文材料中"
                        ),
                        severity="high",
                        requires_rework=True,
                        source="deterministic",
                    )
                )
    return issues


def collect_deterministic_issues(
    papers: Sequence[Paper],
    analyses: Sequence[PaperAnalysis],
    assessments: Sequence[ReproductionAssessment],
    fulltext: FullTextService | None = None,
) -> list[VerificationIssue]:
    papers_by_id = {paper.paper_id: paper for paper in papers}
    analyses_by_id = {item.paper_id: item for item in analyses}
    assessments_by_id = {item.paper_id: item for item in assessments}
    issues: list[VerificationIssue] = []

    for paper_id, paper in papers_by_id.items():
        if paper_id not in analyses_by_id:
            issues.append(
                VerificationIssue(
                    issue_type="analysis_missing",
                    paper_id=paper_id,
                    description=f"{paper.title} 缺少论文分析结果",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        if paper_id not in assessments_by_id:
            issues.append(
                VerificationIssue(
                    issue_type="reproduction_missing",
                    paper_id=paper_id,
                    description=f"{paper.title} 缺少复现评估结果",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )

    for paper_id, analysis in analyses_by_id.items():
        paper = papers_by_id.get(paper_id)
        if paper is None:
            issues.append(
                VerificationIssue(
                    issue_type="paper_unknown",
                    paper_id=paper_id,
                    description=f"分析引用了检索结果中不存在的论文 {paper_id}",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
            continue

        refs = set(analysis.evidence_refs)
        allowed = _allowed_refs(paper)
        anchors = {ref for ref in refs if ref.startswith(f"{paper_id}#")}
        if not refs:
            issues.append(
                VerificationIssue(
                    issue_type="analysis_missing_evidence",
                    paper_id=paper_id,
                    description=f"{paper.title} 的分析没有任何 evidence_refs",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        elif refs - allowed - anchors:
            issues.append(
                VerificationIssue(
                    issue_type="analysis_unsupported_reference",
                    paper_id=paper_id,
                    description=f"{paper.title} 的分析引用了未提供的来源",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        if analysis.analysis_basis == "fulltext" and not (
            (document := fulltext.document(paper.paper_id) if fulltext else None)
            and document.usable
        ):
            issues.append(
                VerificationIssue(
                    issue_type="analysis_fulltext_unavailable",
                    paper_id=paper.paper_id,
                    description=f"{paper.title} 声称基于全文分析，但本次没有可用的全文",
                    severity="high",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        if analysis.analysis_basis == "fulltext" and not analysis.evidence_details:
            issues.append(
                VerificationIssue(
                    issue_type="fulltext_basis_without_evidence",
                    paper_id=paper.paper_id,
                    description=f"{paper.title} 标记为全文分析，但没有给出段落级证据",
                    severity="medium",
                    requires_rework=True,
                    source="deterministic",
                )
            )
        issues.extend(_evidence_detail_issues(analysis.evidence_details, paper, fulltext))

        material = _paper_material(paper, fulltext)
        for claim in analysis.experimental_evidence:
            missing = [num for num in _NUMBER.findall(claim) if num not in material]
            if missing:
                issues.append(
                    VerificationIssue(
                        issue_type="analysis_unsupported_numeric_claim",
                        paper_id=paper_id,
                        description=(
                            f"{paper.title} 的实验结论包含材料中不存在的数值 "
                            f"{missing[:3]}：{claim[:120]}"
                        ),
                        severity="high",
                        requires_rework=True,
                        source="deterministic",
                    )
                )
                break

    for paper_id, assessment in assessments_by_id.items():
        paper = papers_by_id.get(paper_id)
        if paper is None:
            continue
        issues.extend(_reproduction_issues(paper, assessment, fulltext))
        issues.extend(_evidence_detail_issues(assessment.source_evidence, paper, fulltext))
    issues.extend(detect_claim_conflicts(analyses))
    return _dedupe_issues(issues)


def _merge_claim_checks(
    deterministic: Sequence[ClaimVerification],
    model: Sequence[ClaimVerification],
    analyses: Sequence[PaperAnalysis],
) -> list[ClaimVerification]:
    by_analysis = {
        (analysis.paper_id, claim.claim_id): claim
        for analysis in analyses
        for claim in analysis.claims
    }
    model_by_key = {(item.paper_id, item.claim_id): item for item in model}
    merged: list[ClaimVerification] = []
    keys: set[tuple[str, str]] = set()
    for item in deterministic:
        key = (item.paper_id, item.claim_id)
        if key in keys:
            continue
        keys.add(key)
        model_item = model_by_key.get(key)
        source_claim = by_analysis.get(key)
        if item.verdict in {
            "invalid_citation",
            "mismatched",
            "insufficient_evidence",
            "unsupported",
        }:
            merged.append(item)
        elif source_claim and source_claim.status == "inferred":
            merged.append(
                ClaimVerification(
                    paper_id=item.paper_id,
                    claim_id=item.claim_id,
                    statement=item.statement,
                    verdict="needs_human_review",
                    reason="该结论标记为推断，不能升级为原文直接支持",
                    evidence_refs=item.evidence_refs,
                    source="model" if model_item else "deterministic",
                )
            )
        elif model_item is not None:
            merged.append(model_item)
        else:
            merged.append(item)
    for item in model:
        key = (item.paper_id, item.claim_id)
        if key in keys:
            continue
        keys.add(key)
        merged.append(item)
    return merged


def _claim_issue(item: ClaimVerification) -> VerificationIssue | None:
    mapping = {
        "invalid_citation": ("analysis_claim_invalid_citation", "high", True),
        "mismatched": ("analysis_claim_evidence_mismatch", "high", True),
        "insufficient_evidence": ("analysis_claim_insufficient_evidence", "high", True),
        "unsupported": ("analysis_claim_unsupported", "high", True),
        "needs_human_review": ("analysis_claim_needs_review", "medium", False),
    }
    if item.verdict not in mapping:
        return None
    issue_type, severity, rework = mapping[item.verdict]
    if item.verdict == "unsupported" and item.unsupported_numbers:
        issue_type = "analysis_claim_unsupported_numeric"
    return VerificationIssue(
        issue_type=issue_type,
        paper_id=item.paper_id,
        description=f"{item.claim_id}：{item.reason}；{item.statement[:160]}",
        severity=severity,
        requires_rework=rework,
        source=item.source,
    )


def merge_verification(
    model_result: VerificationResult,
    deterministic: Sequence[VerificationIssue],
    *,
    scope: str = "abstract_only",
    citations: Sequence[CitationVerification] = (),
    claim_verifications: Sequence[ClaimVerification] = (),
    analyses: Sequence[PaperAnalysis] = (),
) -> VerificationResult:
    claims = _merge_claim_checks(claim_verifications, model_result.claim_verifications, analyses)
    claim_issues = [issue for item in claims if (issue := _claim_issue(item)) is not None]
    issues = _dedupe_issues([*deterministic, *model_result.issues, *claim_issues])
    blocking = [issue for issue in issues if issue.severity == "high" or issue.requires_rework]
    needs_review = [item for item in claims if item.verdict == "needs_human_review"]
    citations_list = list(citations)
    verified = [item for item in citations_list if item.verdict == "verified"]
    invalid = [item for item in citations_list if item.verdict == "invalid"]
    mismatched = [item for item in citations_list if item.verdict == "mismatched"]
    needs_review_citations = [item for item in citations_list if item.verdict == "needs_review"]
    conflict_issues = [
        issue for issue in issues if issue.issue_type == "analysis_claim_evidence_conflict"
    ]
    passed = (
        not blocking and not needs_review and not needs_review_citations and not conflict_issues
    )
    retry = any(issue.requires_rework for issue in issues) and not passed
    insufficient = [item for item in claims if item.verdict == "insufficient_evidence"]
    unsupported = [
        item for item in claims if item.verdict in {"unsupported", "mismatched", "invalid_citation"}
    ]
    unsupported_text = _dedupe_strings(
        [
            *model_result.unsupported_claims,
            *[issue.description for issue in issues if "unsupported" in issue.issue_type],
            *[f"{item.claim_id}：{item.reason}" for item in unsupported],
        ]
    )
    missing_text = _dedupe_strings(
        [
            *model_result.missing_evidence,
            *[issue.description for issue in issues if "evidence" in issue.issue_type],
            *[f"{item.claim_id}：{item.reason}" for item in insufficient],
        ]
    )
    reviewed = model_result.reviewed_paper_ids or _dedupe_strings(
        [
            *[item.paper_id for item in claims],
            *[item.paper_id for item in citations_list],
        ]
    )
    summary = model_result.verification_summary
    if needs_review or needs_review_citations or conflict_issues:
        summary += " 部分引用仅完成可定位检查，语义支持仍需人工复核。"
    return VerificationResult(
        passed=passed,
        issues=issues,
        unsupported_claims=unsupported_text,
        missing_evidence=missing_text,
        retry_recommended=retry,
        verification_summary=summary,
        scope=scope,
        reviewed_paper_ids=reviewed,
        verified_citations=verified,
        invalid_citations=invalid,
        mismatched_citations=mismatched,
        needs_review_citations=needs_review_citations,
        claim_verifications=claims,
        insufficient_evidence_claims=[
            f"{item.paper_id}:{item.claim_id} {item.statement[:160]}" for item in insufficient
        ],
        needs_human_review_claims=_dedupe_strings(
            [
                *[f"{item.paper_id}:{item.claim_id} {item.reason}" for item in needs_review],
                *[issue.description for issue in conflict_issues],
            ]
        ),
    )


def _parse_model_result(
    raw: dict[str, Any],
    *,
    papers: Sequence[Paper],
    analyses: Sequence[PaperAnalysis],
    scope: str,
) -> VerificationResult:
    paper_ids = {paper.paper_id for paper in papers}
    claims = {
        (analysis.paper_id, claim.claim_id): claim
        for analysis in analyses
        for claim in analysis.claims
    }
    issues: list[VerificationIssue] = []
    for item in raw.get("issues") or []:
        if not isinstance(item, dict):
            continue
        try:
            severity = str(item.get("severity") or "medium").lower()
            issue = VerificationIssue(
                issue_type=str(item.get("issue_type") or "model_issue")[:64],
                paper_id=item.get("paper_id"),
                description=str(item.get("description") or "模型未提供说明")[:1000],
                severity=severity if severity in {"low", "medium", "high"} else "medium",
                requires_rework=bool(item.get("requires_rework")),
                source="model",
            )
        except ValidationError:
            continue
        issues.append(issue)

    claim_checks: list[ClaimVerification] = []
    seen_claim_keys: set[tuple[str, str]] = set()
    for item in raw.get("claim_verifications") or []:
        if not isinstance(item, dict):
            continue
        paper_id = str(item.get("paper_id") or "")
        claim_id = str(item.get("claim_id") or "")
        source_claim = claims.get((paper_id, claim_id))
        verdict = str(item.get("verdict") or "").lower()
        if (
            paper_id not in paper_ids
            or source_claim is None
            or verdict not in get_args(ClaimVerdict)
        ):
            continue
        if source_claim.status == "unknown":
            verdict = "acknowledged_unknown"
        elif verdict == "acknowledged_unknown":
            verdict = "needs_human_review"
        key = (paper_id, claim_id)
        if key in seen_claim_keys:
            continue
        seen_claim_keys.add(key)
        claim_checks.append(
            ClaimVerification(
                paper_id=paper_id,
                claim_id=claim_id,
                statement=source_claim.statement,
                verdict=verdict,
                reason=str(item.get("reason") or "模型未提供理由")[:1000],
                evidence_refs=source_claim.evidence_refs,
                source="model",
            )
        )
    return VerificationResult(
        passed=bool(raw.get("passed", False)),
        issues=_dedupe_issues(issues),
        unsupported_claims=_dedupe_strings(
            (str(item) for item in raw.get("unsupported_claims") or [] if isinstance(item, str)),
            limit=20,
        ),
        missing_evidence=_dedupe_strings(
            (str(item) for item in raw.get("missing_evidence") or [] if isinstance(item, str)),
            limit=20,
        ),
        retry_recommended=bool(raw.get("retry_recommended", False)),
        verification_summary=str(raw.get("verification_summary") or "模型复核未提供摘要")[:1500],
        scope=scope,
        reviewed_paper_ids=[
            str(item) for item in raw.get("reviewed_paper_ids") or [] if str(item) in paper_ids
        ],
        claim_verifications=claim_checks,
    )


class EvidenceVerifier:
    """证据核验 Agent（确定性检查 + 模型语义复核）。"""

    def __init__(self, gateway: ModelGateway, *, fulltext: FullTextService | None = None) -> None:
        self._gateway = gateway
        self._fulltext = fulltext

    async def verify(
        self,
        *,
        plan: dict,
        papers: Sequence[Paper],
        analyses: Sequence[PaperAnalysis],
        assessments: Sequence[ReproductionAssessment],
    ) -> VerificationResult:
        scope = compute_scope(papers, self._fulltext)
        deterministic = collect_deterministic_issues(papers, analyses, assessments, self._fulltext)
        citations = collect_citation_verifications(papers, analyses, assessments, self._fulltext)
        claim_checks = collect_claim_verifications(papers, analyses, self._fulltext)
        response = await self._gateway.generate(
            ModelRequest(
                role=AgentRole.VERIFIER,
                instruction=VERIFIER_INSTRUCTION,
                payload={
                    "research_plan": plan,
                    "papers": [paper.model_dump(mode="json") for paper in papers],
                    "analyses": [item.model_dump(mode="json") for item in analyses],
                    "assessments": [item.model_dump(mode="json") for item in assessments],
                    "deterministic_issues": [
                        issue.model_dump(mode="json") for issue in deterministic
                    ],
                    "deterministic_claim_failures": [
                        item.model_dump(mode="json")
                        for item in claim_checks
                        if item.verdict not in {"needs_human_review", "acknowledged_unknown"}
                    ],
                    "deterministic_citations": [item.model_dump(mode="json") for item in citations],
                    "reviewed_paper_ids": [paper.paper_id for paper in papers],
                    "verification_scope": scope,
                    "fulltext_available": {
                        paper.paper_id: bool(
                            self._fulltext
                            and (doc := self._fulltext.document(paper.paper_id))
                            and doc.usable
                        )
                        for paper in papers
                    },
                },
                response_schema=VERIFICATION_SCHEMA,
                max_tokens=6000,
            )
        )
        model_result = _parse_model_result(
            response.data,
            papers=papers,
            analyses=analyses,
            scope=scope,
        )
        return merge_verification(
            model_result,
            deterministic,
            scope=scope,
            citations=citations,
            claim_verifications=claim_checks,
            analyses=analyses,
        )

    @staticmethod
    def deterministic_only(
        papers: Sequence[Paper],
        analyses: Sequence[PaperAnalysis],
        assessments: Sequence[ReproductionAssessment],
        *,
        reason: str,
        fulltext: FullTextService | None = None,
    ) -> VerificationResult:
        scope = compute_scope(papers, fulltext)
        issues = collect_deterministic_issues(papers, analyses, assessments, fulltext)
        citations = collect_citation_verifications(papers, analyses, assessments, fulltext)
        checks = collect_claim_verifications(papers, analyses, fulltext)
        empty = VerificationResult(
            passed=False,
            issues=[],
            unsupported_claims=[],
            missing_evidence=[],
            retry_recommended=False,
            verification_summary=(
                f"模型复核不可用（{reason}），已降级为确定性核验；"
                f"范围={scope}。字符串可定位不代表语义支持。"
            ),
            scope=scope,
            reviewed_paper_ids=[paper.paper_id for paper in papers],
        )
        return merge_verification(
            empty,
            issues,
            scope=scope,
            citations=citations,
            claim_verifications=checks,
            analyses=analyses,
        )
