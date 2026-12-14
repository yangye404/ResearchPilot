"""研究 Agent 与报告使用的领域数据模型。

这里的模型是 Agent 之间唯一的契约：LLM 的输出必须先经过 Pydantic 校验才能进入
工作流状态，避免"模型说什么就是什么"。

设计要点：

* 所有模型都可以 ``model_dump(mode="json")``，保证工作流状态可序列化；
* 证据引用只允许指向真实提供的材料，并通过 ``AnalysisClaim`` 关联到具体结论；
* ``confidence`` 明确是启发式自评，不是统计校准概率；
* 模拟数据通过 ``is_simulated`` 显式标记，贯穿到最终报告。
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Difficulty = Literal["easy", "medium", "hard", "unknown"]
Severity = Literal["low", "medium", "high"]
ClaimStatus = Literal["supported", "inferred", "unknown"]
ClaimCategory = Literal[
    "background",
    "problem",
    "prior_limitation",
    "innovation",
    "method",
    "architecture",
    "dataset",
    "experiment_setup",
    "metric",
    "result",
    "ablation",
    "limitation",
    "unanswered",
    "other",
]
CitationVerdict = Literal["verified", "invalid", "mismatched", "needs_review"]
ClaimVerdict = Literal[
    "verified",
    "invalid_citation",
    "mismatched",
    "insufficient_evidence",
    "unsupported",
    "needs_human_review",
    "acknowledged_unknown",
]
ReproductionDimension = Literal[
    "code",
    "dataset",
    "environment",
    "architecture",
    "workflow",
    "metrics",
    "hardware",
    "resources",
    "engineering_risk",
    "minimum_scope",
    "comparison_controls",
    "unknowns",
]
InformationProvenance = Literal["paper", "external_source", "estimated", "unverified"]
SectionName = Literal[
    "abstract",
    "introduction",
    "related_work",
    "method",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "references",
    "unknown",
]
FullTextStatus = Literal[
    "not_requested",
    "not_available",
    "fetched",
    "parsed",
    "empty_text",
    "parse_failed",
    "download_failed",
]
EvidenceSource = Literal["metadata", "abstract", "fulltext", "external", "inference"]


class Paper(BaseModel):
    """一篇候选论文。

    可能来自真实数据源（如 arXiv）或本地模拟数据集，由 ``source`` 区分。
    ``source_url`` 是**摘要页**地址，``pdf_url`` 是 PDF 地址；
    本阶段只使用元数据与摘要，不下载 PDF。
    """

    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(min_length=1, max_length=64)
    title: str = Field(min_length=1, max_length=300)
    authors: list[str] = Field(default_factory=list)
    year: int = Field(ge=1900, le=2100)
    abstract: str = Field(default="", max_length=5000)
    keywords: list[str] = Field(default_factory=list)
    source_url: str = Field(default="", max_length=500)
    doi: str | None = Field(default=None, max_length=200)
    code_url: str | None = Field(default=None, max_length=500)
    is_simulated: bool = True
    source: str = Field(default="mock", max_length=32)
    published_date: str | None = Field(default=None, max_length=32)
    pdf_url: str | None = Field(default=None, max_length=500)
    categories: list[str] = Field(default_factory=list, max_length=20)

    @property
    def authors_display(self) -> str:
        """报告中使用的作者展示文本（超过 3 位时截断）。"""
        if not self.authors:
            return "未提供"
        if len(self.authors) <= 3:
            return "、".join(self.authors)
        return "、".join(self.authors[:3]) + f" 等 {len(self.authors)} 人"


class ResearchPlan(BaseModel):
    """研究规划 Agent 的结构化输出。"""

    model_config = ConfigDict(extra="ignore")

    research_question: str = Field(min_length=3, max_length=1000)
    topic: str = Field(min_length=2, max_length=200)
    year_from: int = Field(ge=1900, le=2100)
    year_to: int = Field(ge=1900, le=2100)
    research_goals: list[str] = Field(default_factory=list, max_length=8)
    search_queries: list[str] = Field(default_factory=list, max_length=10)
    constraints: list[str] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def _years_must_be_ordered(self) -> ResearchPlan:
        if self.year_from > self.year_to:
            raise ValueError("year_from 不能大于 year_to")
        return self


class PaperParagraph(BaseModel):
    """全文中的一个段落。

    ``paragraph_id`` 在单篇论文内稳定（``p0001`` 起），配合 ``paper_id`` 组成
    可追溯的证据锚点 ``paper_id#paragraph_id``。
    """

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    paragraph_id: str = Field(min_length=1, max_length=32)
    section: SectionName = "unknown"
    page_start: int = Field(default=1, ge=1)
    page_end: int = Field(default=1, ge=1)
    text: str = Field(min_length=1)
    source_type: Literal["fulltext"] = "fulltext"
    extraction_status: Literal["ok", "partial", "empty"] = "ok"


class FullTextDocument(BaseModel):
    """一篇论文的全文获取与解析结果。"""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    title: str = ""
    source_url: str = ""
    pdf_url: str | None = None
    pdf_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    local_path: str | None = None
    status: FullTextStatus = "not_requested"
    parser: str = "pymupdf"
    parser_version: str | None = None
    page_count: int = Field(default=0, ge=0)
    paragraphs: list[PaperParagraph] = Field(default_factory=list)
    message: str | None = Field(default=None, max_length=500)
    from_cache: bool = False
    byte_size: int | None = Field(default=None, ge=0)

    @property
    def usable(self) -> bool:
        return self.status == "parsed" and bool(self.paragraphs)


class EvidenceRef(BaseModel):
    """一条可追溯的证据引用。

    ``quote`` 必须是**原文摘录**，由解析器提取的段落文本截取而来；
    模型的总结必须放在分析字段里，不能写进 ``quote``。
    """

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    source_type: EvidenceSource
    paragraph_id: str | None = None
    section: str | None = None
    page_start: int | None = Field(default=None, ge=1)
    page_end: int | None = Field(default=None, ge=1)
    quote: str | None = Field(default=None, max_length=1500)
    title: str | None = None
    paper_url: str | None = None
    pdf_url: str | None = None

    @model_validator(mode="after")
    def _pages_must_be_ordered(self) -> EvidenceRef:
        if (
            self.page_start is not None
            and self.page_end is not None
            and self.page_start > self.page_end
        ):
            raise ValueError("page_start 不能大于 page_end")
        return self

    def anchor(self) -> str:
        """紧凑锚点：全文段落用 ``paper_id#paragraph_id``，其余用 ``paper_id``。"""
        if self.paragraph_id:
            return f"{self.paper_id}#{self.paragraph_id}"
        return self.paper_id


class AnalysisClaim(BaseModel):
    """一条结论级主张及其证据状态。

    ``supported`` 表示原文直接支持，``inferred`` 表示基于原文的推断，
    ``unknown`` 表示现有材料无法确定。``evidence_refs`` 使用与
    :class:`PaperAnalysis` 相同的紧凑锚点。
    """

    model_config = ConfigDict(extra="ignore")

    claim_id: str = Field(min_length=1, max_length=32)
    category: ClaimCategory
    statement: str = Field(min_length=1, max_length=1000)
    status: ClaimStatus
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)
    rationale: str = Field(default="", max_length=600)


class PaperAnalysis(BaseModel):
    """单篇论文的分析结果。

    ``evidence_refs`` 必须指向本次实际提供的材料（paper_id / source_url / doi），
    不能引用外部或不存在的来源。
    """

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    research_background: str = Field(default="", max_length=1200)
    research_problem: str = Field(min_length=1, max_length=1000)
    prior_work_limitations: list[str] = Field(default_factory=list, max_length=10)
    architecture: str = Field(default="", max_length=1200)
    key_components: list[str] = Field(default_factory=list, max_length=12)
    method: str = Field(min_length=1, max_length=1000)
    claimed_contributions: list[str] = Field(default_factory=list, max_length=10)
    datasets: list[str] = Field(default_factory=list, max_length=10)
    experimental_setup: list[str] = Field(default_factory=list, max_length=10)
    evaluation_metrics: list[str] = Field(default_factory=list, max_length=10)
    experimental_evidence: list[str] = Field(default_factory=list, max_length=10)
    main_results: list[str] = Field(default_factory=list, max_length=10)
    ablation_studies: list[str] = Field(default_factory=list, max_length=10)
    limitations: list[str] = Field(default_factory=list, max_length=10)
    unanswered_questions: list[str] = Field(default_factory=list, max_length=10)
    evidence_refs: list[str] = Field(default_factory=list, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_note: str = "启发式自评，非统计校准概率"
    analysis_basis: Literal["abstract", "fulltext"] = "abstract"
    evidence_details: list[EvidenceRef] = Field(default_factory=list, max_length=64)
    claims: list[AnalysisClaim] = Field(default_factory=list, max_length=30)
    analyzed_paragraph_ids: list[str] = Field(default_factory=list, max_length=30)


class ReproductionItem(BaseModel):
    """复现评估中的一个维度及其信息来源等级。"""

    model_config = ConfigDict(extra="ignore")

    dimension: ReproductionDimension
    summary: str = Field(min_length=1, max_length=800)
    provenance: InformationProvenance
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    notes: list[str] = Field(default_factory=list, max_length=8)


class ReproductionAssessment(BaseModel):
    """单篇论文的复现评估结果。"""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    code_availability: Literal["available", "not_provided", "unknown"]
    dataset_availability: Literal["available", "mentioned_in_abstract", "not_provided", "unknown"]
    compute_requirements: str = Field(min_length=1, max_length=500)
    estimated_difficulty: Difficulty
    reproduction_risks: list[str] = Field(default_factory=list, max_length=10)
    recommendation: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    code_access_status: Literal["not_checked", "unverified", "reachable", "unreachable"] = (
        "not_checked"
    )
    dataset_access_status: Literal[
        "not_checked", "available", "requires_request", "restricted", "unclear"
    ] = "not_checked"
    license_status: Literal["stated", "unclear", "unknown", "restricted"] = "unknown"
    dimensions: list[ReproductionItem] = Field(default_factory=list, max_length=16)
    source_evidence: list[EvidenceRef] = Field(default_factory=list, max_length=30)
    unknowns: list[str] = Field(default_factory=list, max_length=10)
    next_steps: list[str] = Field(default_factory=list, max_length=10)


class VerificationIssue(BaseModel):
    """证据核验发现的一条问题。"""

    model_config = ConfigDict(extra="ignore")

    issue_type: str = Field(min_length=1, max_length=64)
    paper_id: str | None = None
    description: str = Field(min_length=1, max_length=1000)
    severity: Severity = "medium"
    requires_rework: bool = False
    source: Literal["deterministic", "model"] = "model"


class CitationVerification(BaseModel):
    """一条引用锚点的机械核验结果。"""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    anchor: str
    paragraph_id: str | None = None
    verdict: CitationVerdict
    reason: str = Field(min_length=1, max_length=1000)
    source: Literal["deterministic", "model"] = "deterministic"


class ClaimVerification(BaseModel):
    """一条结论的证据支持判定。"""

    model_config = ConfigDict(extra="ignore")

    paper_id: str
    claim_id: str
    statement: str = Field(min_length=1, max_length=1000)
    verdict: ClaimVerdict
    reason: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(default_factory=list, max_length=10)
    source: Literal["deterministic", "model"] = "deterministic"
    unsupported_numbers: list[str] = Field(default_factory=list)


class VerificationResult(BaseModel):
    """证据核验 Agent 的结构化输出。

    ``scope`` 由实际可用材料决定，区分仅摘要、全文与混合范围。
    """

    model_config = ConfigDict(extra="ignore")

    passed: bool
    issues: list[VerificationIssue] = Field(default_factory=list, max_length=100)
    unsupported_claims: list[str] = Field(default_factory=list, max_length=20)
    missing_evidence: list[str] = Field(default_factory=list, max_length=20)
    retry_recommended: bool = False
    verification_summary: str = Field(min_length=1, max_length=1500)
    scope: Literal["abstract_only", "fulltext", "mixed"] = "abstract_only"
    reviewed_paper_ids: list[str] = Field(default_factory=list)
    verified_citations: list[CitationVerification] = Field(default_factory=list)
    invalid_citations: list[CitationVerification] = Field(default_factory=list)
    mismatched_citations: list[CitationVerification] = Field(default_factory=list)
    needs_review_citations: list[CitationVerification] = Field(default_factory=list)
    claim_verifications: list[ClaimVerification] = Field(default_factory=list, max_length=60)
    insufficient_evidence_claims: list[str] = Field(default_factory=list, max_length=30)
    needs_human_review_claims: list[str] = Field(default_factory=list, max_length=100)
    semantic_support_note: str = (
        "语义支持判定来自模型复核或确定性规则，用于辅助人工判断，不构成绝对事实。"
    )


class WorkflowError(BaseModel):
    """工作流中记录的一条结构化错误。"""

    model_config = ConfigDict(extra="ignore")

    node: str
    category: str
    error_type: str
    message: str = Field(max_length=1000)
    recoverable: bool = True
