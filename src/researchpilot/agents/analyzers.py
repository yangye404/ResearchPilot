"""Paper Analysis 与 Reproduction Assessment 两个专业 Agent。"""

from __future__ import annotations

from typing import Any, get_args

from pydantic import ValidationError

from researchpilot.agents.model import AgentError, AgentRole, ModelGateway, ModelRequest
from researchpilot.schemas import (
    AnalysisClaim,
    ClaimCategory,
    EvidenceRef,
    Paper,
    PaperAnalysis,
    PaperParagraph,
    ReproductionAssessment,
    ReproductionDimension,
    ReproductionItem,
    ResearchPlan,
)

_PARAGRAPH_LIMIT = 1500
_DIMENSIONS = get_args(ReproductionDimension)

ANALYSIS_SCHEMA = """{
  "paper_id": "string, must equal the supplied paper_id",
  "research_background": "string; background and motivating context",
  "research_problem": "string",
  "prior_work_limitations": ["string; limitations or gaps in prior work"],
  "architecture": "string; model architecture and information flow",
  "key_components": ["string; named modules or mechanisms"],
  "method": "string",
  "claimed_contributions": ["string"],
  "datasets": ["string; dataset names and their role; do not invent scale"],
  "experimental_setup": ["string; splits, baselines, protocols stated in the source"],
  "evaluation_metrics": ["string; metric names only when stated"],
  "experimental_evidence": ["string; use '未提供（摘要中未说明实验设置或结果）' when absent"],
  "main_results": ["string; reported results, preserving stated numbers and conditions"],
  "ablation_studies": ["string; ablation settings and conclusions"],
  "limitations": ["string; use '未在摘要中明确说明' when absent"],
  "unanswered_questions": ["string; questions the available material cannot answer"],
  "evidence_refs": ["paragraph anchors for all factual fields, or paper_id for the abstract"],
  "confidence": "number 0.0-1.0, heuristic only",
  "analysis_basis": "abstract | fulltext",
  "claims": [{
    "claim_id": "c001",
    "category": "CATEGORY",
    "statement": "one important conclusion",
    "status": "supported | inferred | unknown",
    "evidence_refs": ["exact anchor for a supplied paragraph, or paper_id for the abstract"],
    "rationale": "why the evidence supports or only motivates this status"
  }]
}""".replace("CATEGORY", " | ".join(get_args(ClaimCategory)))

ANALYZER_INSTRUCTION = (
    "You are a paper analysis agent. Use ONLY the supplied paper metadata, abstract, and "
    "fulltext paragraphs. When fulltext_paragraphs are supplied, prioritize them over the "
    "abstract and cover background, problem, prior-work gaps, innovation, architecture, "
    "datasets, experimental setup, metrics, results, ablations, limitations, and unknowns. "
    "Never invent experimental results, datasets, metrics, or claims that are not in the text. "
    "When the abstract is silent, write '未在摘要中明确说明' or "
    "'未提供（摘要中未说明实验设置或结果）' instead of guessing. "
    "Do not present your own inference as a direct statement from the paper. "
    "confidence is a heuristic self-assessment, not a calibrated probability. "
    "Cite exact anchor values from fulltext_paragraphs. The application attaches verbatim "
    "text and page metadata locally. Do not generate evidence_details yourself. "
    "The full paper.abstract is a separate source: cite the bare paper_id when using it, "
    "even when a shorter PDF paragraph is labeled abstract. Never cite a URL as evidence. "
    "For each number, cite the exact source containing it. Preserve the reported unit, "
    "baseline and conditions, and do not guess missing ones. Do not decode flattened "
    "table superscripts into dimensions. Keep each claim atomic. Include the anchors "
    "supporting narrative details in top-level evidence_refs too. "
    "State when a reported result is from the abstract only, and say which details "
    "the supplied material leaves unknown rather than claiming absence from the paper. "
    "If rework_feedback is present, correct the specific gaps from the supplied sources, "
    "retaining supported information. The feedback itself is not evidence. "
    "If no fulltext_paragraphs are supplied, set analysis_basis='abstract' and do not "
    "claim to have read the full paper. Every supported claim must cite concrete evidence; "
    "use status='inferred' for a reasoned inference and status='unknown' when the material "
    "does not answer the question. Put an unanswered question in claims with status='unknown'."
)

REPRODUCTION_SCHEMA = """{
  "paper_id": "string, must equal the supplied paper_id",
  "code_availability": "available | not_provided | unknown",
  "dataset_availability": "available | mentioned_in_abstract | not_provided | unknown",
  "compute_requirements": "string; 'unknown' when the abstract does not say",
  "estimated_difficulty": "easy | medium | hard | unknown",
  "reproduction_risks": ["string"],
  "recommendation": "string",
  "evidence_refs": ["the bare paper_id only"],
  "code_access_status": "not_checked | unverified | reachable | unreachable",
  "dataset_access_status": "not_checked | available | requires_request | restricted | unclear",
  "license_status": "stated | unclear | unknown | restricted",
  "dimensions": [{
    "dimension": "DIMENSION",
    "summary": "string",
    "provenance": "paper | external_source | estimated | unverified",
    "evidence_refs": ["string"],
    "notes": ["string"]
  }],
  "unknowns": ["string"],
  "next_steps": ["string"]
}""".replace("DIMENSION", " | ".join(_DIMENSIONS))

REPRODUCTION_INSTRUCTION = (
    "You assess reproducibility of a paper using ONLY the supplied metadata, abstract, and "
    "fulltext paragraphs. Cover code, dataset access and license, environment/version "
    "constraints, architecture completeness, training/validation/test workflow, computable "
    "metrics, hardware, time/VRAM/compute risk, engineering difficulties, minimum viable "
    "scope, comparison controls, and unresolved information. "
    "Base code availability strictly on whether code_url is present. "
    "Never invent a repository URL, GPU model, dataset link, training time or cost. "
    "If the abstract does not state compute requirements, use 'unknown'. "
    "Return exactly twelve dimensions, each of these exact keys once: "
    + ", ".join(_DIMENSIONS)
    + ". Use unverified for missing information and specify what is missing. "
    "Use the bare paper_id for the abstract or the supplied anchor for a paragraph "
    "in each dimension. Top-level evidence_refs must be [paper_id] only. "
    "Do not use URLs, bare paragraph numbers or field names as evidence. "
    "Correct any rework_feedback using only source evidence. "
    "For each dimension, mark provenance as paper | external_source | estimated | unverified. "
    "Do not label an estimate or an unchecked link as a confirmed fact. "
    "evidence_refs must only contain values present in the input."
)

_PLACEHOLDER_PREFIXES = (
    "未在",
    "未提供",
    "尚未",
    "暂无",
    "unknown",
    "not stated",
    "not provided",
)


class AnalysisValidationError(AgentError):
    """分析/评估输出无法通过结构校验。"""


def _as_str_list(value: Any, *, limit: int, item_limit: int = 500) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        text = item.strip()[:item_limit]
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _normalize_text(value: Any, *, fallback: str, limit: int = 1000) -> str:
    text = value.strip()[:limit] if isinstance(value, str) else ""
    return text or fallback


def _is_placeholder(text: str) -> bool:
    lowered = text.strip().lower()
    return not lowered or lowered.startswith(_PLACEHOLDER_PREFIXES)


def _normalize_claims(values: Any) -> list[AnalysisClaim]:
    if not isinstance(values, list):
        return []
    claims: list[AnalysisClaim] = []
    seen: set[str] = set()
    used_ids: set[str] = set()
    for index, item in enumerate(values, start=1):
        if not isinstance(item, dict):
            continue
        statement = _normalize_text(item.get("statement"), fallback="", limit=1000)
        if not statement or statement in seen:
            continue
        status = str(item.get("status") or "inferred").strip().lower()
        if status not in {"supported", "inferred", "unknown"}:
            status = "inferred"
        category = str(item.get("category") or "other").strip().lower()
        if category not in get_args(ClaimCategory):
            category = "other"
        refs = _as_str_list(item.get("evidence_refs"), limit=10)
        if status == "unknown":
            refs = []
        claim_id = _normalize_text(item.get("claim_id"), fallback=f"c{index:03d}", limit=32)
        if claim_id in used_ids:
            claim_id = f"c{index:03d}"
            while claim_id in used_ids:
                claim_id = f"{claim_id}x"[:32]
        claims.append(
            AnalysisClaim(
                claim_id=claim_id,
                category=category,
                statement=statement,
                status=status,
                evidence_refs=refs,
                rationale=_normalize_text(item.get("rationale"), fallback="", limit=600),
            )
        )
        used_ids.add(claim_id)
        seen.add(statement)
        if len(claims) >= 30:
            break
    return claims


def _derive_legacy_claims(
    data: dict[str, Any],
    *,
    paper: Paper,
    evidence_details: list[EvidenceRef],
    had_fulltext: bool,
) -> list[AnalysisClaim]:
    refs = [detail.anchor() for detail in evidence_details if detail.source_type == "fulltext"][
        :10
    ] or [paper.paper_id]
    quotes = [
        detail.quote.strip()
        for detail in evidence_details
        if isinstance(detail.quote, str) and detail.quote.strip()
    ]
    fields: list[tuple[str, str]] = [
        ("research_background", "background"),
        ("research_problem", "problem"),
        ("prior_work_limitations", "prior_limitation"),
        ("claimed_contributions", "innovation"),
        ("architecture", "architecture"),
        ("method", "method"),
        ("key_components", "architecture"),
        ("datasets", "dataset"),
        ("experimental_setup", "experiment_setup"),
        ("evaluation_metrics", "metric"),
        ("experimental_evidence", "result"),
        ("main_results", "result"),
        ("ablation_studies", "ablation"),
        ("limitations", "limitation"),
        ("unanswered_questions", "unanswered"),
    ]
    claims: list[AnalysisClaim] = []
    seen: set[str] = set()
    for field, category in fields:
        value = data.get(field)
        values = value if isinstance(value, list) else [value] if isinstance(value, str) else []
        for text in values:
            statement = _normalize_text(text, fallback="", limit=1000)
            if not statement or statement in seen:
                continue
            unknown = _is_placeholder(statement)
            supported = had_fulltext and any(
                statement in quote or quote in statement for quote in quotes if quote
            )
            claims.append(
                AnalysisClaim(
                    claim_id=f"c{len(claims) + 1:03d}",
                    category=category,
                    statement=statement,
                    status="unknown" if unknown else "supported" if supported else "inferred",
                    evidence_refs=[] if unknown else refs,
                )
            )
            seen.add(statement)
            if len(claims) >= 30:
                return claims
    return claims


def _paragraph_evidence(paper: Paper, paragraph: PaperParagraph) -> EvidenceRef:
    return EvidenceRef(
        paper_id=paper.paper_id,
        source_type="fulltext",
        paragraph_id=paragraph.paragraph_id,
        section=paragraph.section,
        page_start=paragraph.page_start,
        page_end=paragraph.page_end,
        quote=paragraph.text[:_PARAGRAPH_LIMIT],
        title=paper.title,
        paper_url=paper.source_url or None,
        pdf_url=paper.pdf_url,
    )


def _analysis_payload(
    plan: ResearchPlan,
    paper: Paper,
    paragraphs: list[PaperParagraph],
    rework_feedback: list[str] | None,
) -> dict[str, Any]:
    """分析和复现评估共享同一份原文范围与引用锚点。"""
    if any(p.paper_id != paper.paper_id for p in paragraphs):
        raise AnalysisValidationError("全文段落与当前论文 ID 不匹配")
    payload: dict[str, Any] = {
        "research_plan": plan.model_dump(mode="json"),
        "paper": paper.model_dump(mode="json"),
        "analysis_scope": "fulltext" if paragraphs else "abstract",
    }
    if rework_feedback:
        payload["rework_feedback"] = rework_feedback
    if paragraphs:
        payload["fulltext_paragraphs"] = [
            {
                "paragraph_id": paragraph.paragraph_id,
                "section": paragraph.section,
                "page_start": paragraph.page_start,
                "page_end": paragraph.page_end,
                "anchor": f"{paper.paper_id}#{paragraph.paragraph_id}",
                "text": paragraph.text[:_PARAGRAPH_LIMIT],
            }
            for paragraph in paragraphs
        ]
    return payload


class PaperAnalysisAgent:
    """单篇论文分析。"""

    def __init__(self, gateway: ModelGateway) -> None:
        self._gateway = gateway

    async def analyze(
        self,
        plan: ResearchPlan,
        paper: Paper,
        *,
        fulltext: list[PaperParagraph] | None = None,
        rework_feedback: list[str] | None = None,
    ) -> PaperAnalysis:
        paragraphs = list(fulltext or [])
        payload = _analysis_payload(plan, paper, paragraphs, rework_feedback)
        response = await self._gateway.generate(
            ModelRequest(
                role=AgentRole.ANALYZER,
                instruction=ANALYZER_INSTRUCTION,
                payload=payload,
                response_schema=ANALYSIS_SCHEMA,
                max_tokens=4000,
            )
        )
        return self._validate(
            response.data,
            paper,
            had_fulltext=bool(paragraphs),
            paragraphs=paragraphs,
        )

    @staticmethod
    def _validate(
        raw: dict[str, Any],
        paper: Paper,
        *,
        had_fulltext: bool = False,
        paragraphs: list[PaperParagraph] | None = None,
    ) -> PaperAnalysis:
        data = dict(raw)
        data["paper_id"] = paper.paper_id
        data["research_background"] = _normalize_text(
            data.get("research_background"),
            fallback="未在可用材料中明确说明研究背景",
            limit=1200,
        )
        data["research_problem"] = _normalize_text(
            data.get("research_problem"), fallback="未在摘要中明确说明研究问题"
        )
        data["method"] = _normalize_text(data.get("method"), fallback="未在摘要中明确说明方法")
        data["architecture"] = _normalize_text(
            data.get("architecture"), fallback=data["method"], limit=1200
        )
        for field in (
            "prior_work_limitations",
            "key_components",
            "claimed_contributions",
            "datasets",
            "experimental_setup",
            "evaluation_metrics",
            "experimental_evidence",
            "main_results",
            "ablation_studies",
            "limitations",
            "unanswered_questions",
        ):
            data[field] = _as_str_list(data.get(field), limit=10)
        data["evidence_refs"] = _as_str_list(data.get("evidence_refs"), limit=34)
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        data["confidence"] = min(1.0, max(0.0, confidence))
        if not data["experimental_evidence"]:
            data["experimental_evidence"] = ["未提供（摘要中未说明实验设置或结果）"]
        if not data["limitations"]:
            data["limitations"] = ["未在摘要中明确说明"]
        if not data["main_results"]:
            data["main_results"] = list(data["experimental_evidence"])

        data["analysis_basis"] = "fulltext" if had_fulltext else "abstract"
        details: list[EvidenceRef] = []
        for item in data.get("evidence_details") or []:
            if not isinstance(item, dict):
                continue
            candidate = {"paper_id": paper.paper_id, **item}
            try:
                details.append(EvidenceRef.model_validate(candidate))
            except ValidationError as exc:
                raise AnalysisValidationError(f"{paper.paper_id} 的证据格式无效") from exc
        for detail in details:
            if detail.paragraph_id:
                anchor = detail.anchor()
                if anchor not in data["evidence_refs"]:
                    data["evidence_refs"].append(anchor)
        data["claims"] = _normalize_claims(data.get("claims"))
        if not data["claims"]:
            data["claims"] = _derive_legacy_claims(
                data,
                paper=paper,
                evidence_details=details,
                had_fulltext=had_fulltext,
            )
        for claim in data["claims"]:
            for ref in claim.evidence_refs:
                if ref not in data["evidence_refs"]:
                    data["evidence_refs"].append(ref)
        # Only resolve anchors against the exact context sent to the model.
        # Preserve explicit quotes (including bad ones) for the verifier.
        supplied = list(paragraphs or [])
        data["analyzed_paragraph_ids"] = [p.paragraph_id for p in supplied]
        cited = set(data["evidence_refs"])
        existing = {detail.anchor() for detail in details}
        missing = cited - existing
        for paragraph in supplied:
            anchor = f"{paper.paper_id}#{paragraph.paragraph_id}"
            if paragraph.paper_id == paper.paper_id and anchor in missing:
                details.append(_paragraph_evidence(paper, paragraph))
        if (
            had_fulltext
            and paper.abstract
            and paper.paper_id not in existing
            and any(paper.paper_id in claim.evidence_refs for claim in data["claims"])
        ):
            for start in range(0, len(paper.abstract), _PARAGRAPH_LIMIT):
                details.append(
                    EvidenceRef(
                        paper_id=paper.paper_id,
                        source_type="abstract",
                        quote=paper.abstract[start : start + _PARAGRAPH_LIMIT],
                        paper_url=paper.source_url or None,
                    )
                )
        data["evidence_details"] = details
        try:
            return PaperAnalysis.model_validate(data)
        except ValidationError as exc:
            raise AnalysisValidationError(
                f"{paper.paper_id} 的分析结果校验失败：{exc.errors()[:3]}"
            ) from exc


class ReproductionAgent:
    """单篇论文的复现评估。"""

    def __init__(self, gateway: ModelGateway) -> None:
        self._gateway = gateway

    async def assess(
        self,
        plan: ResearchPlan,
        paper: Paper,
        *,
        fulltext: list[PaperParagraph] | None = None,
        rework_feedback: list[str] | None = None,
    ) -> ReproductionAssessment:
        paragraphs = list(fulltext or [])
        payload = _analysis_payload(plan, paper, paragraphs, rework_feedback)
        response = await self._gateway.generate(
            ModelRequest(
                role=AgentRole.REPRODUCTION,
                instruction=REPRODUCTION_INSTRUCTION,
                payload=payload,
                response_schema=REPRODUCTION_SCHEMA,
                max_tokens=3000,
            )
        )
        return self._validate(response.data, paper, fulltext=paragraphs)

    @staticmethod
    def _validate(
        raw: dict[str, Any],
        paper: Paper,
        *,
        fulltext: list[PaperParagraph] | None = None,
    ) -> ReproductionAssessment:
        data = dict(raw)
        data["paper_id"] = paper.paper_id
        if data.get("code_availability") not in {"available", "not_provided", "unknown"}:
            data["code_availability"] = "unknown"
        if data.get("dataset_availability") not in {
            "available",
            "mentioned_in_abstract",
            "not_provided",
            "unknown",
        }:
            data["dataset_availability"] = "unknown"
        if data.get("estimated_difficulty") not in {"easy", "medium", "hard", "unknown"}:
            data["estimated_difficulty"] = "unknown"
        data["compute_requirements"] = _normalize_text(
            data.get("compute_requirements"), fallback="unknown", limit=500
        )
        data["recommendation"] = _normalize_text(
            data.get("recommendation"), fallback="摘要信息有限，建议补充全文后再评估"
        )
        data["reproduction_risks"] = _as_str_list(data.get("reproduction_risks"), limit=10) or [
            "摘要信息有限，实际复现成本需全文确认"
        ]
        data["evidence_refs"] = _as_str_list(data.get("evidence_refs"), limit=10)
        data["unknowns"] = _as_str_list(data.get("unknowns"), limit=10)
        data["next_steps"] = _as_str_list(data.get("next_steps"), limit=10)
        if data.get("code_access_status") in {"reachable", "unreachable"}:
            # 本阶段没有访问外部仓库，不能把链接可达性当作已确认事实。
            data["code_access_status"] = "unverified" if paper.code_url else "not_checked"
        if data.get("code_access_status") not in {
            "not_checked",
            "unverified",
            "reachable",
            "unreachable",
        }:
            data["code_access_status"] = "not_checked"
        if data.get("dataset_access_status") not in {
            "not_checked",
            "available",
            "requires_request",
            "restricted",
            "unclear",
        }:
            data["dataset_access_status"] = "not_checked"
        if data.get("license_status") not in {
            "stated",
            "unclear",
            "unknown",
            "restricted",
        }:
            data["license_status"] = "unknown"
        dimensions: list[ReproductionItem] = []
        seen_dimensions: set[str] = set()
        for item in data.get("dimensions") or []:
            if not isinstance(item, dict):
                continue
            dimension = str(item.get("dimension") or "").strip().lower()
            if dimension not in _DIMENSIONS:
                continue
            if dimension in seen_dimensions:
                continue
            summary = _normalize_text(item.get("summary"), fallback="", limit=800)
            provenance = str(item.get("provenance") or "unverified").strip().lower()
            if provenance not in {"paper", "external_source", "estimated", "unverified"}:
                provenance = "unverified"
            if not summary or (
                provenance == "paper" and not _as_str_list(item.get("evidence_refs"), limit=10)
            ):
                provenance = "unverified"
            dimensions.append(
                ReproductionItem(
                    dimension=dimension,
                    summary=summary or "尚未确认",
                    provenance=provenance,
                    evidence_refs=_as_str_list(item.get("evidence_refs"), limit=10),
                    notes=_as_str_list(item.get("notes"), limit=8),
                )
            )
            seen_dimensions.add(dimension)
        cited = {ref for item in dimensions for ref in item.evidence_refs}
        data["source_evidence"] = [
            _paragraph_evidence(paper, paragraph)
            for paragraph in fulltext or []
            if paragraph.paper_id == paper.paper_id
            and f"{paper.paper_id}#{paragraph.paragraph_id}" in cited
        ]
        if not dimensions:
            dimensions = _derive_reproduction_dimensions(data, paper)
        data["dimensions"] = dimensions
        try:
            return ReproductionAssessment.model_validate(data)
        except ValidationError as exc:
            raise AnalysisValidationError(
                f"{paper.paper_id} 的复现评估校验失败：{exc.errors()[:3]}"
            ) from exc


def _derive_reproduction_dimensions(data: dict[str, Any], paper: Paper) -> list[ReproductionItem]:
    """旧模型输出没有维度字段时的最小映射，不把推断升级为事实。"""
    refs = [paper.paper_id]
    if paper.code_url:
        refs.append(paper.code_url)
    code = str(data.get("code_availability") or "unknown")
    datasets = str(data.get("dataset_availability") or "unknown")
    compute = str(data.get("compute_requirements") or "unknown")
    return [
        ReproductionItem(
            dimension="code",
            summary=(
                "元数据提供了代码链接，但未检查仓库是否可访问"
                if paper.code_url
                else "元数据未提供代码链接"
            ),
            provenance="unverified" if paper.code_url else "paper",
            evidence_refs=refs if paper.code_url else [paper.paper_id],
            notes=[f"code_availability={code}"],
        ),
        ReproductionItem(
            dimension="dataset",
            summary=(
                "摘要提及数据集，但获取方式与许可尚未确认"
                if datasets == "mentioned_in_abstract"
                else "未确认数据集获取方式与许可"
            ),
            provenance="paper" if datasets == "mentioned_in_abstract" else "unverified",
            evidence_refs=[paper.paper_id] if datasets == "mentioned_in_abstract" else [],
        ),
        ReproductionItem(
            dimension="hardware",
            summary=compute if compute.lower() not in {"", "unknown"} else "算力需求尚未确认",
            provenance="paper" if compute.lower() not in {"", "unknown"} else "unverified",
            evidence_refs=[paper.paper_id] if compute.lower() not in {"", "unknown"} else [],
        ),
        ReproductionItem(
            dimension="minimum_scope",
            summary=str(data.get("recommendation") or "先补充代码与数据信息，再界定最小复现范围"),
            provenance="estimated",
            evidence_refs=[paper.paper_id],
        ),
        ReproductionItem(
            dimension="unknowns",
            summary="环境版本、训练流程、硬件与数据许可仍待确认",
            provenance="unverified",
            evidence_refs=[],
        ),
    ]
