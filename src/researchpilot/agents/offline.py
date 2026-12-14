"""确定性的离线模型替身。

它**不生成自由文本**：所有内容都逐字取自输入材料或由固定规则拼接，因此：

* 离线运行不联网、不需要 API Key；
* 不会编造摘要里没有的实验结果；
* 输出完全可复现，适合作为测试基线。

它只用于演示与测试，不代表真实模型的行为质量。
"""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar

from researchpilot.agents.model import AgentRole, ModelRequest, ModelResponse
from researchpilot.retrieval import tokenize

_YEAR_RANGE = re.compile(r"((?:19|20)\d{2})\s*[—\-–~至到]\s*((?:19|20)\d{2})")
_ANY_YEAR = re.compile(r"(?:19|20)\d{2}")
_SENTENCE_SPLIT = re.compile(r"(?<=[。！？；;])\s*|(?<=\.)\s+(?=[A-Z])|\n+")

_METHOD_HINTS = (
    "propose",
    "we present",
    "we introduce",
    "network",
    "model",
    "architecture",
    "提出",
    "方法",
    "模型",
    "网络",
    "算法",
)
_CONTRIB_HINTS = (
    "propose",
    "contribution",
    "lightweight",
    "novel",
    "we present",
    "提出",
    "轻量",
    "创新",
    "改进",
)
_EVIDENCE_HINTS = (
    "%",
    "dataset",
    "accuracy",
    "f1",
    "iou",
    "fps",
    "experiment",
    "数据集",
    "实验",
    "精度",
    "准确率",
)
_LIMIT_HINTS = (
    "limitation",
    "limited",
    "however",
    "sensitive",
    "fail",
    "局限",
    "不足",
    "缺点",
    "未给出",
    "未说明",
)
_COMPUTE_HINTS = ("gpu", "tpu", "training", "hours", "算力", "训练", "显卡", "小时")
_DATASET_HINTS = ("dataset", "benchmark", "bench", "数据集")
_ABLATION_HINTS = ("ablation", "remove", "without", "消融", "移除")
_SETUP_HINTS = (
    "split",
    "baseline",
    "train",
    "validation",
    "test",
    "protocol",
    "experiment",
    "实验",
    "训练",
    "测试",
)
_ENVIRONMENT_HINTS = ("pytorch", "tensorflow", "python", "cuda", "version", "依赖", "环境")
_METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "iou", "fps", "map", "auc", "bleu")

_TOPIC_PREFIXES = ("请帮我", "请", "帮我", "麻烦", "分析", "研究", "调研", "评估")


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in _SENTENCE_SPLIT.split(text or "") if part.strip()]


def _pick(sentences: list[str], hints: tuple[str, ...], *, limit: int = 3) -> list[str]:
    picked: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if any(hint in lowered for hint in hints):
            picked.append(sentence[:500])
        if len(picked) >= limit:
            break
    return picked


def _pick_units(
    units: list[dict[str, str]],
    hints: tuple[str, ...],
    *,
    limit: int = 3,
    sections: tuple[str, ...] | None = None,
) -> list[dict[str, str]]:
    picked: list[dict[str, str]] = []
    seen: set[str] = set()
    for unit in units:
        if sections is not None and unit["section"] not in sections:
            continue
        sentence = unit["statement"]
        lowered = sentence.lower()
        if sentence in seen:
            continue
        if any(hint in lowered for hint in hints):
            picked.append(unit)
            seen.add(sentence)
        if len(picked) >= limit:
            break
    return picked


def _metric_names(text: str) -> list[str]:
    lowered = text.lower()
    return [name for name in _METRIC_NAMES if name in lowered]


def _derive_topic(query: str) -> str:
    text = query.strip()
    changed = True
    while changed:
        changed = False
        for prefix in _TOPIC_PREFIXES:
            if text.startswith(prefix) and len(text) > len(prefix):
                text = text[len(prefix) :].strip()
                changed = True
    text = _YEAR_RANGE.sub("", text)
    text = re.sub(r"^\s*年\s*", "", text)
    text = re.sub(r"^\s*(?:19|20)\d{2}\s*年?\s*", "", text)
    text = re.split(r"[，,。;；]", text)[0].strip()
    for suffix in ("研究", "调研", "分析"):
        if text.endswith(suffix) and len(text) > len(suffix) + 1:
            text = text[: -len(suffix)].strip()
    return text or query.strip()[:40]


def _derive_years(query: str, now_year: int) -> tuple[int, int]:
    match = _YEAR_RANGE.search(query)
    if match:
        start, end = int(match.group(1)), int(match.group(2))
    else:
        years = [int(item) for item in _ANY_YEAR.findall(query)]
        if len(years) >= 2:
            start, end = min(years[:2]), max(years[:2])
        elif years:
            start = end = years[0]
        else:
            start, end = now_year - 2, now_year
    start, end = sorted((max(1900, start), min(2100, end)))
    return start, end


def _derive_goals(query: str, topic: str) -> list[str]:
    goals: list[str] = []
    if any(word in query for word in ("比较", "对比")):
        goals.append("比较候选论文的方法特点与创新点")
    if "复现" in query:
        goals.append("评估候选论文的复现难度与主要风险")
    if "局限" in query:
        goals.append("梳理候选论文的局限性")
    if not goals:
        goals.append(f"梳理 {topic} 的主要方法与证据")
    return goals


def _plan(payload: dict[str, Any]) -> dict[str, Any]:
    query = str(payload.get("user_query", ""))
    now_year = int(payload.get("current_year", 2026))
    topic = _derive_topic(query)
    year_from, year_to = _derive_years(query, now_year)
    return {
        "research_question": query.strip(),
        "topic": topic,
        "year_from": year_from,
        "year_to": year_to,
        "research_goals": _derive_goals(query, topic),
        "search_queries": [topic, f"{topic} 方法", f"{topic} 复现"],
        "constraints": [
            "仅使用检索到的论文元数据、摘要与实际提供的全文段落",
            "证据范围以最终核验结果标注的 abstract_only、mixed 或 fulltext 为准",
            "不引用未提供的外部来源",
        ],
    }


def _analysis(payload: dict[str, Any]) -> dict[str, Any]:
    paper = payload.get("paper") or {}
    abstract = str(paper.get("abstract", ""))
    paragraphs = payload.get("fulltext_paragraphs") or []
    if paragraphs:
        source_text = "\n".join(str(item.get("text", "")) for item in paragraphs)
        basis = "fulltext"
        units = [
            {
                "statement": sentence,
                "ref": f"{paper.get('paper_id', '')}#{item.get('paragraph_id', '')}",
                "section": str(item.get("section") or "unknown"),
            }
            for item in paragraphs
            for sentence in _sentences(str(item.get("text", "")))
        ]
    else:
        source_text = abstract
        basis = "abstract"
        units = [
            {
                "statement": sentence,
                "ref": str(paper.get("paper_id", "")),
                "section": "abstract",
            }
            for sentence in _sentences(abstract)
        ]
    sentences = _sentences(source_text)

    problem = sentences[0][:500] if sentences else "摘要未提供研究问题描述"
    backgrounds = _pick_units(
        units,
        ("background", "motivation", "critical", "important", "safety", "安全", "背景"),
        limit=2,
        sections=("abstract", "introduction"),
    )
    prior_limitations = _pick_units(
        units,
        ("however", "gap", "limited", "不足", "尚未"),
        limit=3,
        sections=("introduction", "related_work", "discussion"),
    )
    method_units = _pick_units(
        units,
        _METHOD_HINTS,
        limit=3,
        sections=("abstract", "introduction", "method"),
    )
    contribution_units = _pick_units(
        units,
        _CONTRIB_HINTS,
        limit=3,
        sections=("abstract", "introduction", "method"),
    )
    dataset_units = _pick_units(
        units,
        _DATASET_HINTS,
        limit=3,
        sections=("abstract", "introduction", "method", "experiments"),
    )
    setup_units = _pick_units(
        units,
        _SETUP_HINTS,
        limit=3,
        sections=("method", "experiments"),
    )
    evidence_units = _pick_units(
        units,
        _EVIDENCE_HINTS,
        limit=3,
        sections=("abstract", "results", "conclusion"),
    )
    evidence_units = [
        unit
        for unit in evidence_units
        if not any(hint in unit["statement"].lower() for hint in _ABLATION_HINTS)
    ]
    ablation_units = _pick_units(
        units,
        _ABLATION_HINTS,
        limit=3,
        sections=("experiments", "results", "discussion"),
    )
    limitation_units = _pick_units(
        units,
        _LIMIT_HINTS,
        limit=3,
        sections=("discussion", "conclusion"),
    )
    environment_units = _pick_units(
        units,
        _ENVIRONMENT_HINTS,
        limit=2,
        sections=("method", "experiments", "discussion", "conclusion"),
    )
    not_stated = "未在摘要中明确说明" if basis == "abstract" else "未在所选全文段落中明确说明"
    no_method = (
        "未在摘要中明确说明方法" if basis == "abstract" else "未在所选全文段落中明确说明方法"
    )
    no_evidence = (
        "未提供（摘要中未说明实验设置或结果）"
        if basis == "abstract"
        else "未提供（所选全文段落中未说明实验设置或结果）"
    )

    refs = [str(paper.get("paper_id", ""))]
    if paper.get("source_url"):
        refs.append(str(paper["source_url"]))

    preferred = ("abstract", "method", "experiments", "results")
    ordered = sorted(
        paragraphs,
        key=lambda item: (
            preferred.index(str(item.get("section")))
            if str(item.get("section")) in preferred
            else 99,
            int(item.get("page_start") or 0),
        ),
    )
    claims: list[dict[str, Any]] = []
    seen_claims: set[str] = set()

    def add_claim(
        category: str,
        statement: str,
        *,
        ref: str | None = None,
        status: str = "supported",
    ) -> None:
        text = statement.strip()[:1000]
        if not text or text in seen_claims:
            return
        claims.append(
            {
                "claim_id": f"c{len(claims) + 1:03d}",
                "category": category,
                "statement": text,
                "status": "unknown" if _is_unknown_statement(text) else status,
                "evidence_refs": [ref] if ref and status != "unknown" else [],
                "rationale": "由离线规则从提供材料中抽取，仅用于工程流程验证。",
            }
        )
        seen_claims.add(text)

    for unit in backgrounds[:1]:
        add_claim("background", unit["statement"], ref=unit["ref"])
    add_claim("problem", problem, ref=units[0]["ref"] if units else paper.get("paper_id"))
    for unit in prior_limitations:
        add_claim("prior_limitation", unit["statement"], ref=unit["ref"])
    for unit in contribution_units:
        add_claim("innovation", unit["statement"], ref=unit["ref"])
    for unit in method_units:
        add_claim("method", unit["statement"], ref=unit["ref"])
        add_claim("architecture", unit["statement"], ref=unit["ref"])
    for unit in dataset_units:
        add_claim("dataset", unit["statement"], ref=unit["ref"])
    for unit in setup_units:
        add_claim("experiment_setup", unit["statement"], ref=unit["ref"])
    for unit in evidence_units:
        add_claim("result", unit["statement"], ref=unit["ref"])
    for unit in ablation_units:
        add_claim("ablation", unit["statement"], ref=unit["ref"])
    for unit in limitation_units:
        add_claim("limitation", unit["statement"], ref=unit["ref"])
    metrics = _metric_names(source_text)
    if metrics:
        for metric in metrics:
            metric_unit = next(
                (unit for unit in units if metric in unit["statement"].lower()),
                None,
            )
            add_claim(
                "metric",
                f"Reported metric: {metric}",
                ref=metric_unit["ref"] if metric_unit else None,
            )

    unanswered: list[str] = []
    if not ablation_units:
        unanswered.append("所选材料未提供可核验的消融实验结论")
    if not setup_units:
        unanswered.append("所选材料未明确训练、验证与测试流程")
    if not environment_units or all(
        _is_unknown_statement(item["statement"]) for item in environment_units
    ):
        unanswered.append("所选材料未说明软件环境与关键版本")
    if "not reported" in source_text.lower() or "未报告" in source_text:
        unanswered.append("所选材料明确未报告训练时长或部分实现细节")
    if not _pick(sentences, _COMPUTE_HINTS, limit=1):
        unanswered.append("所选材料未说明硬件、显存或训练时长")
    for question in unanswered:
        add_claim("unanswered", question, status="unknown")

    return {
        "paper_id": paper.get("paper_id", ""),
        "research_background": backgrounds[0]["statement"][:1200] if backgrounds else not_stated,
        "research_problem": problem,
        "prior_work_limitations": [item["statement"] for item in prior_limitations] or [not_stated],
        "architecture": " ".join(item["statement"] for item in method_units)[:1200] or no_method,
        "key_components": [item["statement"] for item in method_units][:6],
        "method": " ".join(item["statement"] for item in method_units)[:1000] or no_method,
        "claimed_contributions": [item["statement"] for item in contribution_units] or [not_stated],
        "datasets": [item["statement"] for item in dataset_units] or [not_stated],
        "experimental_setup": [item["statement"] for item in setup_units] or [not_stated],
        "evaluation_metrics": metrics,
        "experimental_evidence": [item["statement"] for item in evidence_units] or [no_evidence],
        "main_results": [item["statement"] for item in evidence_units] or [no_evidence],
        "ablation_studies": [item["statement"] for item in ablation_units] or [not_stated],
        "limitations": [item["statement"] for item in limitation_units] or [not_stated],
        "unanswered_questions": unanswered,
        "evidence_refs": [ref for ref in refs if ref],
        "confidence": 0.65 if len(abstract) >= 200 else 0.45,
        "analysis_basis": basis,
        "evidence_details": [
            {
                "paper_id": paper.get("paper_id", ""),
                "source_type": "fulltext",
                "paragraph_id": item.get("paragraph_id"),
                "section": item.get("section"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
                "quote": str(item.get("text", ""))[:1500],
            }
            for item in ordered
        ],
        "claims": claims[:30],
        "analyzed_paragraph_ids": [
            str(item.get("paragraph_id")) for item in paragraphs if item.get("paragraph_id")
        ],
    }


def _is_unknown_statement(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in ("未在", "未提供", "未说明", "尚未", "unknown", "not stated")
    )


def _reproduction(payload: dict[str, Any]) -> dict[str, Any]:
    paper = payload.get("paper") or {}
    abstract = str(paper.get("abstract", ""))
    paragraphs = payload.get("fulltext_paragraphs") or []
    source_text = "\n".join(str(item.get("text", "")) for item in paragraphs) or abstract
    lowered = abstract.lower()
    fulltext_sentences = _sentences(source_text)

    has_code = bool(paper.get("code_url"))
    mentions_dataset = any(hint in lowered for hint in _DATASET_HINTS)
    compute_sentences = _pick(fulltext_sentences, _COMPUTE_HINTS, limit=2)
    setup_sentences = _pick(fulltext_sentences, _SETUP_HINTS, limit=2)
    environment_sentences = _pick(fulltext_sentences, _ENVIRONMENT_HINTS, limit=2)
    architecture_sentences = _pick(fulltext_sentences, _METHOD_HINTS, limit=2)
    metrics = _metric_names(source_text)

    risks: list[str] = []
    if not has_code:
        risks.append("论文未提供代码链接，需要自行实现")
    if not mentions_dataset:
        risks.append("摘要未说明数据集获取方式")
    if not compute_sentences:
        risks.append("摘要未说明算力或训练时长")
    risks.append("代码仓库与数据集的可访问性尚未实际检查")

    if has_code:
        difficulty = "medium"
    elif mentions_dataset:
        difficulty = "hard"
    else:
        difficulty = "unknown"

    refs = [str(paper.get("paper_id", ""))]
    if paper.get("source_url"):
        refs.append(str(paper["source_url"]))
    if paper.get("code_url"):
        refs.append(str(paper["code_url"]))

    paper_ref = str(paper.get("paper_id", ""))
    dimensions = [
        {
            "dimension": "code",
            "summary": (
                "元数据提供了代码链接，但离线流程未检查仓库可访问性"
                if has_code
                else "元数据未提供代码仓库链接"
            ),
            "provenance": "unverified" if has_code else "paper",
            "evidence_refs": refs if has_code else [paper_ref],
            "notes": ["code_access_status 未经过网络检查"],
        },
        {
            "dimension": "dataset",
            "summary": (
                "摘要提及数据集；获取方式与许可尚未确认"
                if mentions_dataset
                else "未确认数据集名称、获取方式与许可"
            ),
            "provenance": "paper" if mentions_dataset else "unverified",
            "evidence_refs": [paper_ref] if mentions_dataset else [],
            "notes": ["dataset_access_status=not_checked"],
        },
        {
            "dimension": "environment",
            "summary": (
                "；".join(environment_sentences)
                if environment_sentences
                else "软件环境与关键版本尚未确认"
            ),
            "provenance": "paper" if environment_sentences else "unverified",
            "evidence_refs": [paper_ref] if environment_sentences else [],
        },
        {
            "dimension": "architecture",
            "summary": (
                "；".join(architecture_sentences)
                if architecture_sentences
                else "架构实现细节尚未确认"
            ),
            "provenance": "paper" if architecture_sentences else "unverified",
            "evidence_refs": [paper_ref] if architecture_sentences else [],
        },
        {
            "dimension": "workflow",
            "summary": (
                "；".join(setup_sentences) if setup_sentences else "训练/验证/测试流程尚未确认"
            ),
            "provenance": "paper" if setup_sentences else "unverified",
            "evidence_refs": [paper_ref] if setup_sentences else [],
        },
        {
            "dimension": "metrics",
            "summary": (
                "可计算指标候选：" + "、".join(metrics)
                if metrics
                else "评价指标尚未确认，无法判断能否复算"
            ),
            "provenance": "paper" if metrics else "unverified",
            "evidence_refs": [paper_ref] if metrics else [],
        },
        {
            "dimension": "hardware",
            "summary": (
                "；".join(compute_sentences)
                if compute_sentences
                else "硬件、显存与训练时长尚未确认"
            ),
            "provenance": "paper" if compute_sentences else "unverified",
            "evidence_refs": [paper_ref] if compute_sentences else [],
        },
        {
            "dimension": "resources",
            "summary": "未估算具体显存、训练时长或费用；需要实测或作者说明。",
            "provenance": "estimated",
            "evidence_refs": [paper_ref],
            "notes": ["估计值不代表已验证资源需求"],
        },
        {
            "dimension": "engineering_risk",
            "summary": "；".join(risks),
            "provenance": "estimated",
            "evidence_refs": [paper_ref],
        },
        {
            "dimension": "minimum_scope",
            "summary": "先复现数据加载、模型前向与单一评价指标；暂不扩展到全部实验。",
            "provenance": "estimated",
            "evidence_refs": [paper_ref],
        },
        {
            "dimension": "comparison_controls",
            "summary": "比较时需固定数据划分、预处理、评价指标与运行环境。",
            "provenance": "estimated",
            "evidence_refs": [paper_ref],
        },
        {
            "dimension": "unknowns",
            "summary": "代码可访问性、数据许可、环境版本、训练流程和硬件需求仍待核实。",
            "provenance": "unverified",
            "evidence_refs": [],
        },
    ]
    unknowns = [
        "代码仓库是否可访问",
        "数据集获取方式与许可",
        "环境依赖与关键版本",
        "训练、验证、测试流程",
        "硬件、显存与训练时长",
    ]
    return {
        "paper_id": paper.get("paper_id", ""),
        "code_availability": "available" if has_code else "not_provided",
        "dataset_availability": "mentioned_in_abstract" if mentions_dataset else "unknown",
        "compute_requirements": (
            "；".join(compute_sentences)[:500] if compute_sentences else "unknown"
        ),
        "estimated_difficulty": difficulty,
        "reproduction_risks": risks or ["摘要信息有限，实际复现成本仍需全文确认"],
        "recommendation": (
            "可优先尝试复现：代码与数据集信息相对齐全。"
            if has_code and mentions_dataset
            else "建议先补充代码或数据获取信息，再决定是否投入复现。"
        ),
        "evidence_refs": [ref for ref in refs if ref],
        "code_access_status": "unverified" if has_code else "not_checked",
        "dataset_access_status": "not_checked",
        "license_status": "unknown",
        "dimensions": dimensions,
        "unknowns": unknowns,
        "next_steps": [
            "核对代码仓库能否匿名访问及许可",
            "确认数据集下载、申请与许可条款",
            "从全文或仓库补齐环境版本与训练流程",
            "在目标硬件上做最小前向/训练计时",
        ],
    }


def _verification(payload: dict[str, Any]) -> dict[str, Any]:
    issues = list(payload.get("deterministic_issues") or [])
    papers = {str(item.get("paper_id")): item for item in payload.get("papers") or []}
    citations = {
        (str(item.get("paper_id")), str(item.get("anchor"))): item
        for item in payload.get("deterministic_citations") or []
    }
    claim_checks: list[dict[str, Any]] = []
    for analysis in payload.get("analyses") or []:
        paper_id = str(analysis.get("paper_id") or "")
        paper = papers.get(paper_id) or {}
        details: dict[str, list[str]] = {}
        for detail in analysis.get("evidence_details") or []:
            if detail.get("paragraph_id"):
                anchor = f"{paper_id}#{detail['paragraph_id']}"
                details.setdefault(anchor, []).append(str(detail.get("quote") or ""))
        for claim in analysis.get("claims") or []:
            status = str(claim.get("status") or "")
            claim_id = str(claim.get("claim_id") or "")
            refs = [str(ref) for ref in claim.get("evidence_refs") or []]
            if status == "unknown":
                verdict = "acknowledged_unknown"
                reason = "结论已明确标为无法确定"
            elif not refs:
                verdict = "insufficient_evidence"
                reason = "结论没有证据引用"
            else:
                citation_values = [citations.get((paper_id, ref)) for ref in refs]
                bad = [
                    item
                    for item in citation_values
                    if item and item.get("verdict") in {"invalid", "mismatched"}
                ]
                if bad:
                    verdict = "invalid_citation"
                    reason = str(bad[0].get("reason") or "引用无法定位")
                elif status == "inferred":
                    verdict = "needs_human_review"
                    reason = "推断结论需要人工确认，不能升级为原文直接支持"
                else:
                    evidence = " ".join(
                        str(
                            " ".join(details.get(ref, []))
                            or (paper.get("abstract") if ref == paper_id else "")
                        )
                        for ref in refs
                    )
                    claim_terms = tokenize(str(claim.get("statement") or ""))
                    evidence_terms = tokenize(evidence)
                    overlap = (
                        len(claim_terms & evidence_terms) / len(claim_terms)
                        if claim_terms and evidence_terms
                        else 0.0
                    )
                    if overlap >= 0.12:
                        verdict = "verified"
                        reason = "离线语义规则判断引用与结论直接相关"
                    else:
                        verdict = "needs_human_review"
                        reason = f"词项重合度较低（{overlap:.2f}），需要人工复核"
            claim_checks.append(
                {
                    "paper_id": paper_id,
                    "claim_id": claim_id,
                    "statement": str(claim.get("statement") or ""),
                    "verdict": verdict,
                    "reason": reason,
                    "evidence_refs": refs,
                }
            )
    scope = str(payload.get("verification_scope") or "abstract_only")
    return {
        "passed": not issues,
        "issues": issues,
        "unsupported_claims": [
            item["description"]
            for item in issues
            if "unsupported" in str(item.get("issue_type", ""))
        ],
        "missing_evidence": [
            item["description"] for item in issues if "evidence" in str(item.get("issue_type", ""))
        ],
        "retry_recommended": any(item.get("requires_rework") for item in issues),
        "verification_summary": (
            "基于提供材料的离线确定性核验与规则复核；未读取网页或图表。"
            if issues
            else "离线规则未发现机械错误；语义支持仍需人工复核。"
        ),
        "scope": scope,
        "reviewed_paper_ids": list(payload.get("reviewed_paper_ids") or []),
        "claim_verifications": claim_checks,
    }


class OfflineResearchModel:
    """确定性替身：不联网、不调用真实模型。"""

    _HANDLERS: ClassVar[dict[AgentRole, Any]] = {
        AgentRole.PLANNER: _plan,
        AgentRole.ANALYZER: _analysis,
        AgentRole.REPRODUCTION: _reproduction,
        AgentRole.VERIFIER: _verification,
    }

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        data = self._HANDLERS[request.role](dict(request.payload))
        return ModelResponse(data=data, raw_text=json.dumps(data, ensure_ascii=False))
