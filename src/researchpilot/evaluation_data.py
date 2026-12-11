"""真实论文段落检索评估的数据规范、加载器与校验器。

本模块只处理**已经解析好的**论文段落，不下载 PDF、不重新解析全文。
真实语料默认放在 ``eval_data/real/<dataset>/``，该目录在 ``.gitignore``
中默认不提交；原始 PDF、段落文本和标注是否可再分发由数据使用者确认。

一个数据集目录至少包含：

* ``corpus.jsonl``：每行一篇论文及其段落；
* ``queries.jsonl``：每行一条查询及人工标注；
* 可选 ``dataset.json``：数据集名称、版本、许可、标注协议和文件名。

也支持单个 ``.json`` 文件，结构为 ``{"manifest": {...}, "papers": [...], "queries": [...]}``。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from researchpilot.errors import EvaluationDataError
from researchpilot.schemas import FullTextDocument, Paper, PaperParagraph

_WHITESPACE = re.compile(r"\s+")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class RelevanceLabel(BaseModel):
    """一条人工相关性标注。

    ``status=candidate`` 表示模型或人工候选，**不参与指标计算**；
    只有 ``status=confirmed`` 才作为真值。
    """

    model_config = ConfigDict(extra="forbid")

    paper_id: str = Field(min_length=1, max_length=64)
    paragraph_id: str = Field(min_length=1, max_length=32)
    status: Literal["confirmed", "candidate"] = "confirmed"
    rationale: str | None = Field(default=None, max_length=1000)


class EvaluationQuery(BaseModel):
    """一条检索评估查询。"""

    model_config = ConfigDict(extra="forbid")

    query_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=2000)
    category: str = Field(min_length=1, max_length=64)
    relevant: list[RelevanceLabel] = Field(default_factory=list, max_length=200)
    notes: str | None = Field(default=None, max_length=2000)


class EvaluationPaper(BaseModel):
    """一篇真实评估论文及其已解析段落。"""

    model_config = ConfigDict(extra="forbid")

    paper: Paper
    pdf_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    pdf_path: str | None = Field(default=None, max_length=500)
    license: str = Field(min_length=1, max_length=500)
    parser: str = Field(min_length=1, max_length=64)
    parser_version: str = Field(min_length=1, max_length=64)
    parser_config: dict[str, Any] = Field(default_factory=dict)
    parse_status: Literal["parsed", "empty_text", "parse_failed", "unavailable"] = "parsed"
    parse_message: str | None = Field(default=None, max_length=500)
    retrieved_at: str | None = Field(default=None, max_length=64)
    paragraphs: list[PaperParagraph] = Field(default_factory=list)

    @field_validator("pdf_sha256", mode="before")
    @classmethod
    def _normalize_hash(cls, value: object) -> str:
        text = str(value or "").strip().lower()
        if not _SHA256.fullmatch(text):
            raise ValueError("pdf_sha256 必须是 64 位十六进制 SHA-256")
        return text

    @model_validator(mode="after")
    def _must_be_real_paper(self) -> EvaluationPaper:
        if self.paper.is_simulated:
            raise ValueError("真实评估论文必须设置 paper.is_simulated=false")
        if self.paper.source.strip().lower() == "mock":
            raise ValueError("真实评估论文不能使用 paper.source=mock")
        return self

    def as_fulltext_document(self) -> FullTextDocument:
        """Expose the exact saved corpus through the same model as a parsed PDF."""
        return FullTextDocument(
            paper_id=self.paper.paper_id,
            title=self.paper.title,
            source_url=self.paper.source_url,
            pdf_url=self.paper.pdf_url,
            pdf_sha256=self.pdf_sha256,
            local_path=self.pdf_path,
            status="not_available" if self.parse_status == "unavailable" else self.parse_status,
            parser=self.parser,
            parser_version=self.parser_version,
            page_count=max((paragraph.page_end for paragraph in self.paragraphs), default=0),
            paragraphs=list(self.paragraphs),
            message=self.parse_message,
        )


class DatasetManifest(BaseModel):
    """数据集级元数据；可由 ``dataset.json`` 提供。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    version: str = Field(default="1", min_length=1, max_length=32)
    description: str = Field(default="", max_length=2000)
    license: str = Field(default="", max_length=500)
    annotation_protocol: str = Field(default="", max_length=5000)
    corpus_file: str = Field(default="corpus.jsonl", min_length=1, max_length=200)
    queries_file: str = Field(default="queries.jsonl", min_length=1, max_length=200)


class EvaluationDataset(BaseModel):
    """加载后的真实评估数据集。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    name: str
    version: str
    description: str = ""
    license: str = ""
    annotation_protocol: str = ""
    papers: list[EvaluationPaper]
    queries: list[EvaluationQuery]
    source_path: str
    corpus_sha256: str
    queries_sha256: str
    dataset_sha256: str

    @property
    def paragraph_count(self) -> int:
        return sum(len(paper.paragraphs) for paper in self.papers)


class ValidationIssue(BaseModel):
    """一条数据校验问题。"""

    model_config = ConfigDict(extra="forbid")

    severity: Literal["error", "warning"]
    code: str
    message: str
    paper_id: str | None = None
    paragraph_id: str | None = None
    query_id: str | None = None


class ValidationResult(BaseModel):
    """数据集完整性校验结果。"""

    model_config = ConfigDict(extra="forbid")

    valid: bool
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    confirmed_label_count: int = 0
    candidate_label_count: int = 0
    paragraph_count: int = 0
    papers_without_paragraphs: list[str] = Field(default_factory=list)
    parse_failures: list[str] = Field(default_factory=list)
    empty_text_papers: list[str] = Field(default_factory=list)
    unavailable_papers: list[str] = Field(default_factory=list)
    unscored_query_ids: list[str] = Field(default_factory=list)

    def summary(self) -> str:
        return (
            f"valid={self.valid} errors={len(self.errors)} warnings={len(self.warnings)} "
            f"paragraphs={self.paragraph_count} confirmed_labels={self.confirmed_label_count} "
            f"candidate_labels={self.candidate_label_count}"
        )


def evaluation_paper_from_document(
    paper: Paper,
    document: FullTextDocument,
    *,
    pdf_sha256: str,
    license: str,
    pdf_path: str | None = None,
    parser_config: dict[str, Any] | None = None,
) -> EvaluationPaper:
    """把现有 ``FullTextDocument`` 转成评估语料记录，不重新下载或解析。

    这是为了方便从本地已解析结果构建 ``corpus.jsonl``；调用方仍需提供
    PDF 内容哈希和许可信息。
    """
    if paper.paper_id != document.paper_id:
        raise EvaluationDataError(
            f"论文 {paper.paper_id} 与全文文档 {document.paper_id} 的 ID 不一致"
        )
    if document.pdf_sha256 and document.pdf_sha256 != pdf_sha256.strip().lower():
        raise EvaluationDataError(f"论文 {paper.paper_id} 的 PDF 与已解析字节指纹不一致")
    if paper.is_simulated or paper.source.strip().lower() == "mock":
        raise EvaluationDataError(f"论文 {paper.paper_id} 是模拟数据，不能进入真实评估语料")
    status_map = {
        "parsed": "parsed",
        "empty_text": "empty_text",
        "parse_failed": "parse_failed",
    }
    parse_status = status_map.get(document.status, "unavailable")
    return EvaluationPaper(
        paper=paper,
        pdf_sha256=pdf_sha256,
        pdf_path=pdf_path,
        license=license,
        parser=document.parser or "pymupdf",
        parser_version=document.parser_version or "unknown",
        parser_config=parser_config or {},
        parse_status=parse_status,
        parse_message=document.message,
        paragraphs=list(document.paragraphs) if document.status == "parsed" else [],
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )


def _read_jsonl(path: Path, model: type[BaseModel]) -> list[Any]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise EvaluationDataError(f"无法读取评估文件 {path}: {exc}") from exc

    records: list[Any] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            records.append(model.model_validate_json(line))
        except ValidationError as exc:
            raise EvaluationDataError(f"{path}:{line_number} 数据格式错误：{exc}") from exc
    return records


def _safe_child(base: Path, relative: str) -> Path:
    target = (base / relative).expanduser().resolve()
    if not target.is_relative_to(base.resolve()):
        raise EvaluationDataError(f"数据集文件不能位于数据集目录之外：{relative!r}")
    return target


def _load_manifest(directory: Path) -> DatasetManifest:
    manifest_path = directory / "dataset.json"
    if not manifest_path.exists():
        return DatasetManifest(name=directory.name)
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        return DatasetManifest.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        raise EvaluationDataError(f"{manifest_path} 数据集清单无效：{exc}") from exc


def load_dataset(path: str | Path) -> EvaluationDataset:
    """加载真实评估数据集；只做格式解析与文件指纹，不做语义校验。"""
    source = Path(path).expanduser().resolve()
    if not source.exists():
        raise EvaluationDataError(f"评估数据路径不存在：{source}")

    if source.is_dir():
        manifest = _load_manifest(source)
        corpus_path = _safe_child(source, manifest.corpus_file)
        queries_path = _safe_child(source, manifest.queries_file)
        if not corpus_path.is_file():
            raise EvaluationDataError(f"缺少语料文件：{corpus_path}")
        if not queries_path.is_file():
            raise EvaluationDataError(f"缺少查询文件：{queries_path}")

        try:
            corpus_bytes = corpus_path.read_bytes()
            queries_bytes = queries_path.read_bytes()
        except OSError as exc:
            raise EvaluationDataError(f"无法读取评估文件：{exc}") from exc
        papers = _read_jsonl(corpus_path, EvaluationPaper)
        queries = _read_jsonl(queries_path, EvaluationQuery)
        dataset_hash = _sha256_bytes(corpus_bytes + b"\0" + queries_bytes)
        return EvaluationDataset(
            name=manifest.name,
            version=manifest.version,
            description=manifest.description,
            license=manifest.license,
            annotation_protocol=manifest.annotation_protocol,
            papers=papers,
            queries=queries,
            source_path=str(source),
            corpus_sha256=_sha256_bytes(corpus_bytes),
            queries_sha256=_sha256_bytes(queries_bytes),
            dataset_sha256=dataset_hash,
        )

    if source.suffix.lower() != ".json":
        raise EvaluationDataError(f"评估数据必须是目录或 .json 文件，当前为：{source}")

    try:
        raw_bytes = source.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationDataError(f"{source} 不是有效的 JSON 文件：{exc}") from exc
    if not isinstance(payload, dict):
        raise EvaluationDataError(f"{source} 必须是包含 papers 与 queries 的 JSON 对象")

    try:
        manifest_payload = payload.get("manifest")
        manifest = (
            DatasetManifest.model_validate(manifest_payload)
            if manifest_payload
            else DatasetManifest(name=source.stem)
        )
        papers = [EvaluationPaper.model_validate(item) for item in payload.get("papers") or []]
        queries = [EvaluationQuery.model_validate(item) for item in payload.get("queries") or []]
    except ValidationError as exc:
        raise EvaluationDataError(f"{source} 数据格式错误：{exc}") from exc

    corpus_bytes = _canonical_bytes([paper.model_dump(mode="json") for paper in papers])
    queries_bytes = _canonical_bytes([query.model_dump(mode="json") for query in queries])
    return EvaluationDataset(
        name=manifest.name,
        version=manifest.version,
        description=manifest.description,
        license=manifest.license,
        annotation_protocol=manifest.annotation_protocol,
        papers=papers,
        queries=queries,
        source_path=str(source),
        corpus_sha256=_sha256_bytes(corpus_bytes),
        queries_sha256=_sha256_bytes(queries_bytes),
        dataset_sha256=_sha256_bytes(raw_bytes),
    )


def _normalized_text(text: str) -> str:
    return _WHITESPACE.sub(" ", text.strip().lower())


def _issue(
    severity: Literal["error", "warning"],
    code: str,
    message: str,
    *,
    paper_id: str | None = None,
    paragraph_id: str | None = None,
    query_id: str | None = None,
) -> ValidationIssue:
    return ValidationIssue(
        severity=severity,
        code=code,
        message=message,
        paper_id=paper_id,
        paragraph_id=paragraph_id,
        query_id=query_id,
    )


def validate_dataset(
    dataset: EvaluationDataset,
    *,
    verify_pdf_files: bool = True,
) -> ValidationResult:
    """校验引用完整性、重复项、哈希和页面等异常。

    错误会阻止评估；警告会随报告保留，但不阻止已经可计算的结果。
    """
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []
    papers_without_paragraphs: list[str] = []
    parse_failures: list[str] = []
    empty_text_papers: list[str] = []
    unavailable_papers: list[str] = []
    unscored_query_ids: list[str] = []
    confirmed_count = 0
    candidate_count = 0

    paper_counts = Counter(paper.paper.paper_id for paper in dataset.papers)
    for paper_id, count in paper_counts.items():
        if count > 1:
            errors.append(
                _issue(
                    "error",
                    "duplicate_paper_id",
                    f"论文 ID 重复出现 {count} 次：{paper_id}",
                    paper_id=paper_id,
                )
            )

    papers_by_id = {}
    paragraphs_by_key: dict[tuple[str, str], PaperParagraph] = {}
    text_locations: dict[str, tuple[str, str]] = {}
    source_root = Path(dataset.source_path)
    source_is_dir = source_root.is_dir()

    for record in dataset.papers:
        paper_id = record.paper.paper_id
        papers_by_id.setdefault(paper_id, record)
        if not record.paper.source_url.strip():
            errors.append(
                _issue(
                    "error",
                    "missing_source_url",
                    f"论文 {paper_id} 缺少原始来源 URL。",
                    paper_id=paper_id,
                )
            )
        if record.parse_status == "parse_failed":
            parse_failures.append(paper_id)
        elif record.parse_status == "empty_text":
            empty_text_papers.append(paper_id)
        elif record.parse_status == "unavailable":
            unavailable_papers.append(paper_id)
        if record.parse_status != "parsed" and record.paragraphs:
            errors.append(
                _issue(
                    "error",
                    "parse_status_paragraph_conflict",
                    f"论文 {paper_id} 的 parse_status={record.parse_status!r}，但仍包含段落。",
                    paper_id=paper_id,
                )
            )
        if not record.paragraphs:
            papers_without_paragraphs.append(paper_id)
            if record.parse_status == "parse_failed":
                code = "paper_parse_failed"
                message = f"论文 {paper_id} 解析失败，不进入检索语料。"
            elif record.parse_status == "empty_text":
                code = "paper_empty_text"
                message = f"论文 {paper_id} 没有可提取文本，不进入检索语料。"
            elif record.parse_status == "unavailable":
                code = "paper_unavailable"
                message = f"论文 {paper_id} 的全文不可用，不进入检索语料。"
            else:
                code = "paper_without_paragraphs"
                message = f"论文 {paper_id} 没有可用全文段落，不进入检索语料。"
            warnings.append(_issue("warning", code, message, paper_id=paper_id))

        seen_texts: dict[str, str] = {}
        for paragraph in record.paragraphs:
            key = (paragraph.paper_id, paragraph.paragraph_id)
            if paragraph.paper_id != paper_id:
                errors.append(
                    _issue(
                        "error",
                        "paragraph_paper_mismatch",
                        f"段落 {paragraph.paragraph_id} 的 paper_id 与所属论文不一致。",
                        paper_id=paper_id,
                        paragraph_id=paragraph.paragraph_id,
                    )
                )
            if key in paragraphs_by_key:
                errors.append(
                    _issue(
                        "error",
                        "duplicate_paragraph_id",
                        f"段落 ID 重复：{paper_id}#{paragraph.paragraph_id}",
                        paper_id=paper_id,
                        paragraph_id=paragraph.paragraph_id,
                    )
                )
                continue
            paragraphs_by_key[key] = paragraph
            if not paragraph.text.strip():
                errors.append(
                    _issue(
                        "error",
                        "empty_paragraph_text",
                        f"段落 {paper_id}#{paragraph.paragraph_id} 文本为空。",
                        paper_id=paper_id,
                        paragraph_id=paragraph.paragraph_id,
                    )
                )
            if paragraph.page_start > paragraph.page_end:
                errors.append(
                    _issue(
                        "error",
                        "invalid_page_range",
                        f"段落 {paper_id}#{paragraph.paragraph_id} 的页码范围无效："
                        f"{paragraph.page_start}-{paragraph.page_end}",
                        paper_id=paper_id,
                        paragraph_id=paragraph.paragraph_id,
                    )
                )
            normalized = _normalized_text(paragraph.text)
            if normalized:
                first_id = seen_texts.get(normalized)
                if first_id is not None:
                    warnings.append(
                        _issue(
                            "warning",
                            "duplicate_paragraph_text",
                            f"论文 {paper_id} 中段落 {first_id} 与 "
                            f"{paragraph.paragraph_id} 文本重复。",
                            paper_id=paper_id,
                            paragraph_id=paragraph.paragraph_id,
                        )
                    )
                else:
                    seen_texts[normalized] = paragraph.paragraph_id
                first_location = text_locations.get(normalized)
                if first_location is None:
                    text_locations[normalized] = (paper_id, paragraph.paragraph_id)
                elif first_location[0] != paper_id:
                    warnings.append(
                        _issue(
                            "warning",
                            "duplicate_paragraph_text_across_papers",
                            f"段落 {first_location[0]}#{first_location[1]} 与 "
                            f"{paper_id}#{paragraph.paragraph_id} 文本重复。",
                            paper_id=paper_id,
                            paragraph_id=paragraph.paragraph_id,
                        )
                    )

        if verify_pdf_files and record.pdf_path:
            if not source_is_dir:
                warnings.append(
                    _issue(
                        "warning",
                        "pdf_path_not_verifiable",
                        f"论文 {paper_id} 的 pdf_path 在单文件数据集模式中无法校验。",
                        paper_id=paper_id,
                    )
                )
            else:
                try:
                    pdf_path = _safe_child(source_root, record.pdf_path)
                except EvaluationDataError as exc:
                    errors.append(
                        _issue(
                            "error",
                            "pdf_path_outside_dataset",
                            str(exc),
                            paper_id=paper_id,
                        )
                    )
                else:
                    if not pdf_path.is_file():
                        warnings.append(
                            _issue(
                                "warning",
                                "pdf_file_missing",
                                f"论文 {paper_id} 的 PDF 不在本地：{record.pdf_path}",
                                paper_id=paper_id,
                            )
                        )
                    else:
                        try:
                            actual = _sha256_bytes(pdf_path.read_bytes())
                        except OSError as exc:
                            errors.append(
                                _issue(
                                    "error",
                                    "pdf_read_failed",
                                    f"无法读取论文 {paper_id} 的 PDF：{exc}",
                                    paper_id=paper_id,
                                )
                            )
                        else:
                            if actual != record.pdf_sha256:
                                errors.append(
                                    _issue(
                                        "error",
                                        "pdf_hash_mismatch",
                                        f"论文 {paper_id} 的 PDF SHA-256 不匹配："
                                        f"记录 {record.pdf_sha256}，实际 {actual}",
                                        paper_id=paper_id,
                                    )
                                )

    query_ids = Counter(query.query_id for query in dataset.queries)
    for query_id, count in query_ids.items():
        if count > 1:
            errors.append(
                _issue(
                    "error",
                    "duplicate_query_id",
                    f"查询 ID 重复出现 {count} 次：{query_id}",
                    query_id=query_id,
                )
            )
    query_texts = Counter(_normalized_text(query.text) for query in dataset.queries)
    for text, count in query_texts.items():
        if count > 1:
            warnings.append(
                _issue(
                    "warning",
                    "duplicate_query_text",
                    f"相同查询文本出现 {count} 次：{text[:80]}",
                )
            )

    for query in dataset.queries:
        query_confirmed = 0
        seen_labels: set[tuple[str, str]] = set()
        if not query.text.strip():
            errors.append(
                _issue(
                    "error",
                    "empty_query_text",
                    f"查询 {query.query_id} 的文本为空。",
                    query_id=query.query_id,
                )
            )
        if not query.category.strip():
            errors.append(
                _issue(
                    "error",
                    "empty_query_category",
                    f"查询 {query.query_id} 的类别为空。",
                    query_id=query.query_id,
                )
            )
        if not query.relevant:
            warnings.append(
                _issue(
                    "warning",
                    "query_without_relevance",
                    f"查询 {query.query_id} 没有任何相关性标注。",
                    query_id=query.query_id,
                )
            )
        for label in query.relevant:
            key = (label.paper_id, label.paragraph_id)
            if key in seen_labels:
                errors.append(
                    _issue(
                        "error",
                        "duplicate_relevance_label",
                        f"查询 {query.query_id} 重复标注段落 "
                        f"{label.paper_id}#{label.paragraph_id}。",
                        paper_id=label.paper_id,
                        paragraph_id=label.paragraph_id,
                        query_id=query.query_id,
                    )
                )
            seen_labels.add(key)
            if label.paper_id not in papers_by_id:
                errors.append(
                    _issue(
                        "error",
                        "unknown_relevance_paper",
                        f"查询 {query.query_id} 引用了不存在的论文 {label.paper_id}。",
                        paper_id=label.paper_id,
                        query_id=query.query_id,
                    )
                )
            if key not in paragraphs_by_key:
                errors.append(
                    _issue(
                        "error",
                        "unknown_relevance_paragraph",
                        f"查询 {query.query_id} 引用了不存在的段落 "
                        f"{label.paper_id}#{label.paragraph_id}。",
                        paper_id=label.paper_id,
                        paragraph_id=label.paragraph_id,
                        query_id=query.query_id,
                    )
                )
            if label.status == "confirmed":
                confirmed_count += 1
                query_confirmed += 1
            else:
                candidate_count += 1
        if query_confirmed == 0:
            unscored_query_ids.append(query.query_id)
            warnings.append(
                _issue(
                    "warning",
                    "query_without_confirmed_relevance",
                    f"查询 {query.query_id} 没有已确认相关段落，"
                    "将从 Hit@K/MRR/Recall@K 的分母中排除。",
                    query_id=query.query_id,
                )
            )

    if not dataset.papers:
        errors.append(_issue("error", "empty_corpus", "数据集没有论文，无法进行真实检索评估。"))
    if not paragraphs_by_key:
        errors.append(
            _issue(
                "error",
                "empty_paragraph_corpus",
                "数据集没有任何可用全文段落，无法进行真实检索评估。",
            )
        )
    if not dataset.queries:
        errors.append(_issue("error", "empty_queries", "数据集没有查询，无法计算检索指标。"))

    return ValidationResult(
        valid=not errors,
        errors=errors,
        warnings=warnings,
        confirmed_label_count=confirmed_count,
        candidate_label_count=candidate_count,
        paragraph_count=len(paragraphs_by_key),
        papers_without_paragraphs=papers_without_paragraphs,
        parse_failures=parse_failures,
        empty_text_papers=empty_text_papers,
        unavailable_papers=unavailable_papers,
        unscored_query_ids=unscored_query_ids,
    )


def load_valid_dataset(
    path: str | Path,
    *,
    verify_pdf_files: bool = True,
) -> tuple[EvaluationDataset, ValidationResult]:
    """加载并校验数据集；有错误时抛出带明细的 ``EvaluationDataError``。"""
    dataset = load_dataset(path)
    validation = validate_dataset(dataset, verify_pdf_files=verify_pdf_files)
    if not validation.valid:
        details = "；".join(issue.message for issue in validation.errors[:8])
        raise EvaluationDataError(f"评估数据校验失败：{details}")
    return dataset, validation


__all__ = [
    "DatasetManifest",
    "EvaluationDataset",
    "EvaluationPaper",
    "EvaluationQuery",
    "RelevanceLabel",
    "ValidationIssue",
    "ValidationResult",
    "evaluation_paper_from_document",
    "load_dataset",
    "load_valid_dataset",
    "validate_dataset",
]
