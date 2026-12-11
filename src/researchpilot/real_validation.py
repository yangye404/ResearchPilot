"""最小真实论文端到端验证。

本模块复用现有的 arXiv 数据源、PDF 下载器、PDF 解析器、全文服务与
LangGraph 工作流，把一篇真实论文固化为独立的本地验证数据集，并逐条运行
研究问题。默认输出自动核验结果，按需生成独立的人工复核模板。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from researchpilot.agents.model import ResearchModel
from researchpilot.application import ResearchRequest, execute_research
from researchpilot.config import Settings
from researchpilot.documents import (
    FetchResult,
    FullTextService,
    PdfFetcher,
    PdfFetchError,
    parse_pdf,
)
from researchpilot.errors import ResearchPilotError
from researchpilot.evaluation_data import (
    EvaluationDataset,
    EvaluationPaper,
    EvaluationQuery,
    evaluation_paper_from_document,
    load_dataset,
    load_valid_dataset,
    validate_dataset,
)
from researchpilot.findings import read_findings
from researchpilot.report import render_failure_report
from researchpilot.repositories.base import BasePaperRepository, PaperRepository, SearchOutcome
from researchpilot.research import WorkflowResult, build_initial_state
from researchpilot.schemas import FullTextDocument, Paper
from researchpilot.snapshots import CorpusSnapshot

REAL_DATA_CLASSIFICATION = "real_academic_paper"
_HUMAN_REVIEW_FILENAME = "human_review.pending.json"
UNVERIFIED_LICENSE_NOTE = (
    "unknown: license/use restrictions were not verified; consult source_url before redistribution"
)

_ARXIV_ID = re.compile(
    r"(?P<id>(?:\d{4}\.\d{4,5}|[a-z][a-z\-]*(?:\.[A-Z]{2})?/\d{7}))(?:v\d+)?",
    re.IGNORECASE,
)
_UNSAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_FAKE_SOURCES = frozenset({"mock", "test_fixture", "fixture", "synthetic"})

DEFAULT_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "q01-core-method",
        "What is the core method proposed by the paper?",
        "method",
    ),
    (
        "q02-model-inputs",
        "What input information does the model use?",
        "model_structure",
    ),
    (
        "q03-data-and-metrics",
        "What datasets and evaluation metrics are used?",
        "dataset",
    ),
    (
        "q04-reported-results",
        "What experimental results are reported?",
        "result",
    ),
    (
        "q05-reproduction-gaps",
        "Which implementation details or reproduction conditions remain undisclosed?",
        "other",
    ),
)


class RealValidationError(ResearchPilotError):
    """真实论文验证流程中的可诊断错误。"""

    def __init__(self, message: str, *, category: str = "real_validation_error") -> None:
        super().__init__(message)
        self.category = category


def normalize_arxiv_id(value: str) -> str:
    """接受裸 ID、``arxiv:`` 前缀或 arXiv abs/pdf URL，返回不带版本号的 ID。"""
    match = _ARXIV_ID.search((value or "").strip())
    if match is None:
        raise RealValidationError(
            f"无法识别 arXiv ID：{value!r}",
            category="invalid_arxiv_id",
        )
    return match.group("id")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    return _UNSAFE_NAME.sub("_", value).strip("._") or "paper"


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, values: Sequence[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        json.dumps(
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item,
            ensure_ascii=False,
            sort_keys=True,
        )
        for item in values
    ]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def default_validation_queries() -> list[EvaluationQuery]:
    """五个验证问题；没有问题级人工相关性标注。"""
    return [
        EvaluationQuery(
            query_id=query_id,
            text=text,
            category=category,
            relevant=[],
            notes=(
                "Stage 6 validation prompt without confirmed relevance labels; "
                "must not be used to compute retrieval metrics."
            ),
        )
        for query_id, text, category in DEFAULT_QUESTIONS
    ]


def _ensure_real_paper(paper: Paper) -> None:
    source = paper.source.strip().lower()
    if paper.is_simulated or source in _FAKE_SOURCES:
        raise RealValidationError(
            f"论文 {paper.paper_id} 被标记为模拟/夹具数据，不能进入真实验证",
            category="non_real_paper",
        )
    if not paper.source_url.lower().startswith(("http://", "https://")):
        raise RealValidationError(
            f"论文 {paper.paper_id} 缺少可复核的 http(s) 来源 URL",
            category="invalid_source_url",
        )


def _prepare_output_dir(target: Path, *, force: bool) -> None:
    target.mkdir(parents=True, exist_ok=True)
    protected = (
        target / "dataset.json",
        target / "corpus.jsonl",
        target / "queries.jsonl",
        target / "acquisition.json",
    )
    existing = [path.name for path in protected if path.exists()]
    if existing and not force:
        raise RealValidationError(
            f"目标目录已有真实验证文件 {existing}；如确认覆盖请显式使用 --force",
            category="dataset_exists",
        )


def _acquisition_payload(
    *,
    status: str,
    request: dict[str, Any],
    license_note: str,
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "classification": REAL_DATA_CLASSIFICATION,
        "status": status,
        "request": request,
        "created_at": _now(),
        "paper": None,
        "license": {
            "recorded_value": license_note,
            "verified": False,
            "note": (
                "The acquisition workflow does not infer a license from the PDF. "
                "Unknown values remain explicitly unknown."
            ),
        },
        "pdf": None,
        "parser": None,
        "dataset": None,
        "errors": [],
    }


def _result_from_provenance(
    provenance: dict[str, Any],
    *,
    dataset_dir: Path,
    provenance_path: Path,
) -> dict[str, Any]:
    return {
        "status": provenance["status"],
        "claim": "real_academic_paper",
        "dataset_dir": str(dataset_dir),
        "provenance_path": str(provenance_path),
        "paper_id": (provenance.get("paper") or {}).get("paper_id"),
        "pdf_sha256": (provenance.get("pdf") or {}).get("sha256"),
        "parse_status": (provenance.get("parser") or {}).get("status"),
        "paragraph_count": int((provenance.get("parser") or {}).get("paragraph_count") or 0),
        "dataset_fingerprint": (provenance.get("dataset") or {}).get("fingerprint"),
        "validation": (provenance.get("dataset") or {}).get("validation"),
        "errors": provenance["errors"],
    }


def acquire_arxiv_paper(
    dataset_dir: str | Path,
    *,
    repository: PaperRepository,
    fetcher: PdfFetcher,
    paper_id: str | None = None,
    query: str | None = None,
    license_note: str | None = None,
    max_results: int = 1,
    questions: Sequence[EvaluationQuery] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """获取一篇真实 arXiv 论文并写入独立评估数据集。

    失败不会伪造 PDF 或段落。``acquisition.json`` 始终记录元数据请求、
    PDF 哈希（若已下载）、解析器版本和可诊断的失败阶段。
    """
    if bool(paper_id) == bool(query):
        raise RealValidationError(
            "必须且只能指定 --arxiv-id 或 --query 之一",
            category="invalid_acquisition_request",
        )
    if not 1 <= max_results <= 5:
        raise RealValidationError(
            "单次真实获取最多 5 篇，且至少为 1 篇",
            category="invalid_acquisition_request",
        )

    target = Path(dataset_dir).expanduser().resolve()
    _prepare_output_dir(target, force=force)
    provenance_path = target / "acquisition.json"
    paper_ref = str(paper_id or query or "").strip()
    license_value = (license_note or "").strip() or UNVERIFIED_LICENSE_NOTE
    request = {
        "mode": "arxiv_id" if paper_id else "query",
        "paper_id": normalize_arxiv_id(paper_id) if paper_id else None,
        "query": (query or "").strip() or None,
        "max_results": max_results,
    }
    provenance = _acquisition_payload(
        status="metadata_requested",
        request=request,
        license_note=license_value,
    )

    try:
        if paper_id:
            selected = repository.get(normalize_arxiv_id(paper_id))
            if selected is None:
                provenance["status"] = "not_found"
                provenance["errors"].append(
                    {
                        "stage": "metadata",
                        "category": "paper_not_found",
                        "error_type": "PaperNotFound",
                        "message": f"arXiv id_list 未返回论文 {paper_ref}",
                    }
                )
                _write_json(provenance_path, provenance)
                return _result_from_provenance(
                    provenance,
                    dataset_dir=target,
                    provenance_path=provenance_path,
                )
        else:
            outcome = repository.search_detailed(
                [str(query)],
                year_from=1900,
                year_to=2100,
                limit=max_results,
            )
            if not outcome.papers:
                provenance["status"] = "not_found"
                provenance["errors"].append(
                    {
                        "stage": "metadata",
                        "category": "paper_not_found",
                        "error_type": "SearchOutcome",
                        "message": (f"检索 {query!r} 未返回论文；search_status={outcome.status}"),
                    }
                )
                if outcome.errors:
                    provenance["errors"].extend(
                        {
                            "stage": "metadata",
                            "category": "paper_source_partial",
                            "error_type": "SearchOutcome",
                            "message": message,
                        }
                        for message in outcome.errors
                    )
                _write_json(provenance_path, provenance)
                return _result_from_provenance(
                    provenance,
                    dataset_dir=target,
                    provenance_path=provenance_path,
                )
            selected = outcome.papers[0]
            if outcome.errors:
                provenance["errors"].extend(
                    {
                        "stage": "metadata",
                        "category": "paper_source_partial",
                        "error_type": "SearchOutcome",
                        "message": message,
                    }
                    for message in outcome.errors
                )
    except Exception as exc:
        provenance["status"] = "metadata_failed"
        provenance["errors"].append(
            {
                "stage": "metadata",
                "category": "paper_source_unavailable",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
        _write_json(provenance_path, provenance)
        return _result_from_provenance(
            provenance,
            dataset_dir=target,
            provenance_path=provenance_path,
        )

    try:
        _ensure_real_paper(selected)
    except RealValidationError as exc:
        provenance["status"] = "invalid_metadata"
        provenance["errors"].append(
            {
                "stage": "metadata",
                "category": exc.category,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
        )
        _write_json(provenance_path, provenance)
        return _result_from_provenance(
            provenance,
            dataset_dir=target,
            provenance_path=provenance_path,
        )

    provenance["paper"] = selected.model_dump(mode="json")
    provenance["retrieved_at"] = _now()

    try:
        fetched = fetcher.fetch(selected, force=force)
    except PdfFetchError as exc:
        provenance["status"] = "download_failed"
        provenance["errors"].append(
            {
                "stage": "pdf_download",
                "category": exc.category,
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
        _write_json(provenance_path, provenance)
        return _result_from_provenance(
            provenance,
            dataset_dir=target,
            provenance_path=provenance_path,
        )

    pdf_dir = target / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = pdf_dir / f"{_safe_name(selected.paper_id)}.pdf"
    try:
        shutil.copyfile(fetched.path, pdf_path)
        pdf_sha256 = _sha256_file(pdf_path)
    except OSError as exc:
        provenance["status"] = "storage_failed"
        provenance["errors"].append(
            {
                "stage": "pdf_storage",
                "category": "pdf_storage_failed",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
        _write_json(provenance_path, provenance)
        return _result_from_provenance(
            provenance,
            dataset_dir=target,
            provenance_path=provenance_path,
        )

    provenance["pdf"] = {
        "url": selected.pdf_url,
        "sha256": pdf_sha256,
        "path": pdf_path.relative_to(target).as_posix(),
        "byte_size": pdf_path.stat().st_size,
        "from_cache": fetched.from_cache,
    }

    document = parse_pdf(
        pdf_path,
        paper_id=selected.paper_id,
        title=selected.title,
        source_url=selected.source_url,
        pdf_url=selected.pdf_url,
        from_cache=fetched.from_cache,
        byte_size=pdf_path.stat().st_size,
    )
    provenance["parser"] = {
        "name": document.parser,
        "version": document.parser_version,
        "status": document.status,
        "message": document.message,
        "page_count": document.page_count,
        "paragraph_count": len(document.paragraphs),
        "config": {
            "max_paragraph_chars": 1200,
            "min_paragraph_chars": 25,
        },
    }

    try:
        record = evaluation_paper_from_document(
            selected,
            document,
            pdf_sha256=pdf_sha256,
            license=license_value,
            pdf_path=provenance["pdf"]["path"],
            parser_config=provenance["parser"]["config"],
        ).model_copy(update={"retrieved_at": provenance["retrieved_at"]})
    except Exception as exc:
        provenance["status"] = "dataset_conversion_failed"
        provenance["errors"].append(
            {
                "stage": "dataset_conversion",
                "category": "dataset_conversion_failed",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
        _write_json(provenance_path, provenance)
        return _result_from_provenance(
            provenance,
            dataset_dir=target,
            provenance_path=provenance_path,
        )

    validation_queries = list(questions or default_validation_queries())
    manifest = {
        "name": target.name,
        "version": "1",
        "description": (
            "Single-paper real validation dataset acquired from arXiv; "
            "questions are validation prompts without confirmed relevance labels."
        ),
        "license": license_value,
        "annotation_protocol": (
            "No human relevance labels are present. Do not compute Hit@K, MRR or "
            "Recall@K from this pilot dataset until a reviewer adds confirmed labels."
        ),
        "corpus_file": "corpus.jsonl",
        "queries_file": "queries.jsonl",
    }
    _write_json(target / "dataset.json", manifest)
    _write_jsonl(target / "corpus.jsonl", [record])
    _write_jsonl(target / "queries.jsonl", validation_queries)

    try:
        dataset = load_dataset(target)
        validation = validate_dataset(dataset)
    except Exception as exc:
        provenance["status"] = "dataset_validation_failed"
        provenance["errors"].append(
            {
                "stage": "dataset_validation",
                "category": "dataset_validation_failed",
                "error_type": type(exc).__name__,
                "message": str(exc)[:1000],
            }
        )
    else:
        provenance["dataset"] = {
            "name": dataset.name,
            "version": dataset.version,
            "fingerprint": dataset.dataset_sha256,
            "corpus_sha256": dataset.corpus_sha256,
            "queries_sha256": dataset.queries_sha256,
            "paper_count": len(dataset.papers),
            "paragraph_count": dataset.paragraph_count,
            "query_count": len(dataset.queries),
            "validation": validation.model_dump(mode="json"),
        }
        if validation.valid and document.status == "parsed" and document.paragraphs:
            provenance["status"] = "ready"
        elif document.status == "parsed" and document.paragraphs:
            provenance["status"] = "dataset_invalid"
        else:
            provenance["status"] = f"parse_{document.status}"

    _write_json(provenance_path, provenance)
    return _result_from_provenance(
        provenance,
        dataset_dir=target,
        provenance_path=provenance_path,
    )


class DatasetPdfFetcher:
    """只提供已固化到真实数据目录中的 PDF，不发起网络下载。"""

    def __init__(self, pdf_path: Path, *, expected_sha256: str) -> None:
        self.pdf_path = pdf_path
        self.cache_dir = pdf_path.parent
        self.expected_sha256 = expected_sha256

    def fetch(self, paper: Paper, *, force: bool = False) -> FetchResult:
        if not self.pdf_path.is_file():
            raise PdfFetchError(
                f"真实数据集中的 PDF 不存在：{self.pdf_path}",
                category="dataset_pdf_missing",
            )
        actual = _sha256_file(self.pdf_path)
        if actual != self.expected_sha256:
            raise PdfFetchError(
                f"真实数据集 PDF SHA-256 不匹配：期望 {self.expected_sha256}，实际 {actual}",
                category="pdf_hash_mismatch",
            )
        return FetchResult(
            path=self.pdf_path,
            from_cache=True,
            byte_size=self.pdf_path.stat().st_size,
        )

    def invalidate(self, paper_id: str) -> None:
        """不删除已验证的真实数据；解析失败交给上层显式处理。"""

    def close(self) -> None:
        return None


class FixedPaperRepository(BasePaperRepository):
    """把工作流固定在验证数据集中的一篇论文上。"""

    source = "real_dataset"

    def __init__(self, paper: Paper) -> None:
        _ensure_real_paper(paper)
        self.paper = paper

    def get(self, paper_id: str) -> Paper | None:
        return self.paper if paper_id == self.paper.paper_id else None

    def search_detailed(
        self,
        queries: Sequence[str],
        *,
        year_from: int,
        year_to: int,
        limit: int = 10,
    ) -> SearchOutcome:
        return SearchOutcome(
            papers=[self.paper] if limit > 0 else [],
            status="ok",
            source=self.paper.source,
            queries=list(queries),
            considered=1,
        )


def _seeded_fulltext_service(record: EvaluationPaper, dataset_root: Path) -> FullTextService:
    """用已解析真实语料驱动现有全文服务，确保工作流不重新下载。"""
    if not record.pdf_path:
        raise RealValidationError(
            f"论文 {record.paper.paper_id} 缺少本地 PDF 路径",
            category="dataset_pdf_missing",
        )
    pdf_path = (dataset_root / record.pdf_path).resolve()
    if not pdf_path.is_relative_to(dataset_root.resolve()):
        raise RealValidationError(
            "数据集 PDF 路径逃逸出数据集目录",
            category="dataset_pdf_path_invalid",
        )
    document = record.as_fulltext_document().model_copy(
        update={
            "local_path": str(pdf_path),
            "from_cache": True,
            "byte_size": pdf_path.stat().st_size if pdf_path.exists() else None,
        }
    )

    def parser(*args: Any, **kwargs: Any) -> FullTextDocument:
        return document.model_copy(deep=True)

    return FullTextService(
        DatasetPdfFetcher(pdf_path, expected_sha256=record.pdf_sha256),
        parser=parser,
        max_papers=1,
    )


def _select_record(
    dataset: EvaluationDataset,
    *,
    dataset_root: Path,
    paper_id: str | None,
) -> EvaluationPaper:
    if paper_id:
        record = next(
            (item for item in dataset.papers if item.paper.paper_id == paper_id),
            None,
        )
        if record is None:
            raise RealValidationError(
                f"数据集中没有论文 {paper_id}",
                category="paper_not_found",
            )
    elif len(dataset.papers) == 1:
        record = dataset.papers[0]
    else:
        raise RealValidationError(
            "数据集包含多篇论文；真实验证运行必须用 --paper-id 明确选择一篇",
            category="ambiguous_paper_selection",
        )

    _ensure_real_paper(record.paper)
    if record.parse_status != "parsed" or not record.paragraphs:
        raise RealValidationError(
            f"论文 {record.paper.paper_id} 没有已解析段落；parse_status={record.parse_status}",
            category="no_real_fulltext",
        )
    if not record.pdf_path:
        raise RealValidationError(
            f"论文 {record.paper.paper_id} 缺少本地 PDF，无法复核 SHA-256",
            category="dataset_pdf_missing",
        )
    pdf_path = (dataset_root / record.pdf_path).resolve()
    if not pdf_path.is_file():
        raise RealValidationError(
            f"论文 PDF 不存在：{pdf_path}",
            category="dataset_pdf_missing",
        )
    if _sha256_file(pdf_path) != record.pdf_sha256:
        raise RealValidationError(
            f"论文 {record.paper.paper_id} 的 PDF SHA-256 已变化",
            category="pdf_hash_mismatch",
        )
    return record


def _safe_query_filename(query_id: str) -> str:
    return _safe_name(query_id)


def _analysis_for_paper(state: dict[str, Any], paper_id: str) -> dict[str, Any]:
    return next(
        (item for item in state.get("paper_analyses") or [] if item.get("paper_id") == paper_id),
        {},
    )


def _assessment_for_paper(state: dict[str, Any], paper_id: str) -> dict[str, Any]:
    return next(
        (
            item
            for item in state.get("reproduction_assessments") or []
            if item.get("paper_id") == paper_id
        ),
        {},
    )


def _evidence_packet(
    state: dict[str, Any],
    record: EvaluationPaper,
) -> list[dict[str, Any]]:
    packet: list[dict[str, Any]] = []
    for item in (state.get("evidence_paragraphs") or {}).get(record.paper.paper_id, []):
        packet.append(
            {
                "paper_id": item.get("paper_id"),
                "paragraph_id": item.get("paragraph_id"),
                "section": item.get("section"),
                "page_start": item.get("page_start"),
                "page_end": item.get("page_end"),
                "text": item.get("text"),
                "source_type": "fulltext",
            }
        )
    return packet


def _machine_check(
    *,
    result: WorkflowResult,
    record: EvaluationPaper,
    expected_snapshot: CorpusSnapshot,
    markdown_path: Path,
    json_path: Path,
) -> dict[str, Any]:
    state = dict(result.state)
    findings = read_findings(state)
    verification = findings.verification.model_dump(mode="json") if findings.verification else {}
    analysis = _analysis_for_paper(state, record.paper.paper_id)
    evidence = (state.get("evidence_paragraphs") or {}).get(record.paper.paper_id, [])
    fulltext_status = (state.get("fulltext_status") or {}).get(record.paper.paper_id, {})
    citations = [
        *list(verification.get("verified_citations") or []),
        *list(verification.get("invalid_citations") or []),
        *list(verification.get("mismatched_citations") or []),
        *list(verification.get("needs_review_citations") or []),
    ]
    invalid_citations = len(verification.get("invalid_citations") or [])
    mismatched_citations = len(verification.get("mismatched_citations") or [])
    claim_verifications = [
        finding.verification
        for paper in findings.papers
        if paper.paper_id == record.paper.paper_id
        for finding in paper.claims
        if finding.verification is not None
    ]
    invalid_claim_checks = [
        item
        for item in claim_verifications
        if item.verdict in {"invalid_citation", "mismatched", "unsupported"}
    ]
    unsupported_numbers = [
        issue
        for issue in verification.get("issues") or []
        if "unsupported_numeric" in str(issue.get("issue_type") or "")
    ]
    evidence_ids = {str(item.get("paragraph_id") or "") for item in evidence}
    stored = {
        item.paragraph_id: item.model_dump(mode="json") for item in expected_snapshot.paragraphs
    }
    snapshot_id = (state.get("retrieval_snapshot") or {}).get("snapshot_id")
    all_evidence_from_pdf = (
        bool(evidence)
        and snapshot_id == expected_snapshot.snapshot_id
        and all(item == stored.get(item.get("paragraph_id")) for item in evidence)
    )
    citations_exist = bool(citations) and invalid_citations == 0 and mismatched_citations == 0
    return {
        "verification_type": "automated_rules_and_model_assistance",
        "not_human_review": True,
        "run_status": result.status,
        "run_succeeded": result.succeeded,
        "fulltext_status": fulltext_status.get("status"),
        "fulltext_paragraph_count": fulltext_status.get("paragraph_count"),
        "analysis_basis": analysis.get("analysis_basis"),
        "evidence_paragraph_ids": sorted(evidence_ids),
        "retrieval_snapshot_id": snapshot_id,
        "all_evidence_from_pdf_corpus": all_evidence_from_pdf,
        "citation_count": len(citations),
        "verified_citation_count": len(verification.get("verified_citations") or []),
        "invalid_citation_count": invalid_citations,
        "mismatched_citation_count": mismatched_citations,
        "needs_review_citation_count": len(verification.get("needs_review_citations") or []),
        "citations_exist_and_quotes_match": citations_exist,
        "claim_check_count": len(claim_verifications),
        "invalid_claim_check_count": len(invalid_claim_checks),
        "unsupported_numeric_issue_count": len(unsupported_numbers),
        "verification_passed": bool(verification.get("passed")),
        "verification_scope": verification.get("scope"),
        "markdown_report_written": markdown_path.is_file(),
        "json_report_written": json_path.is_file(),
        "error_categories": [item.get("category") for item in result.errors],
    }


def _human_review_template(
    *,
    dataset: EvaluationDataset,
    record: EvaluationPaper,
    generated_at: str,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "record_type": "human_review",
        "review_status": "pending",
        "reviewer": None,
        "reviewed_at": None,
        "important_note": (
            "This template is NOT completed human review. Automated checks are stored "
            "separately in machine_verification.json."
        ),
        "dataset": {
            "name": dataset.name,
            "fingerprint": dataset.dataset_sha256,
            "paper_id": record.paper.paper_id,
            "paper_title": record.paper.title,
            "pdf_sha256": record.pdf_sha256,
        },
        "generated_at": generated_at,
        "records": records,
    }


def _render_human_record(
    *,
    query: EvaluationQuery,
    state: dict[str, Any],
    record: EvaluationPaper,
    run_status: str,
) -> dict[str, Any]:
    paper_id = record.paper.paper_id
    return {
        "query_id": query.query_id,
        "question": query.text,
        "actual_retrieved_paper_id": paper_id,
        "actual_retrieved_paragraphs": _evidence_packet(state, record),
        "findings": read_findings(state).model_dump(mode="json"),
        "agent_answer": _analysis_for_paper(state, paper_id),
        "reproduction_assessment": _assessment_for_paper(state, paper_id),
        "run_status": run_status,
        "citations_exist": None,
        "citations_support_claims": None,
        "missing_key_evidence": None,
        "unsupported_experimental_numbers": None,
        "human_judgment": None,
        "notes": None,
        "review_status": "pending",
    }


def render_real_validation_markdown(manifest: dict[str, Any]) -> str:
    """渲染真实验证汇总报告；不输出任何伪造的检索指标。"""
    dataset = manifest["dataset"]
    paper = manifest["paper"]
    machine = manifest["machine_summary"]
    snapshot = manifest.get("retrieval_snapshot")
    review_pending = machine.get("human_review_status") == "pending"
    review_status = (
        "`pending`，已生成待填写模板。" if review_pending else "未启用（`not_requested`）。"
    )
    lines = [
        "# ResearchPilot 真实论文端到端验证",
        "",
        "> **数据分类**：本报告只使用一篇从真实学术来源获取并解析的论文。"
        "`real=True`、`paper.is_simulated=false`，没有使用 `[TEST FIXTURE ONLY]` 数据。",
        "",
        "## 来源与数据完整性",
        "",
        f"- **分类代码**：`{REAL_DATA_CLASSIFICATION}`",
        f"- **论文**：{paper['title']}",
        f"- **作者**：{'、'.join(paper.get('authors') or []) or '未提供'}",
        f"- **年份**：{paper['year']}",
        f"- **来源**：`{paper['source']}` / `{paper['paper_id']}`",
        f"- **摘要页**：{paper['source_url']}",
        f"- **PDF**：{paper.get('pdf_url') or '未提供'}",
        f"- **PDF SHA-256**：`{dataset['pdf_sha256']}`",
        f"- **获取时间**：{dataset['retrieved_at']}",
        f"- **许可记录**：{dataset['license']}",
        f"- **解析器**：`{dataset['parser']} {dataset['parser_version']}`",
        f"- **解析结果**：`{dataset['parse_status']}`，"
        f"{dataset['page_count']} 页 / {dataset['paragraph_count']} 段",
        f"- **数据集指纹**：`{dataset['fingerprint']}`",
        f"- **数据集路径**：`{dataset['path']}`",
        *([f"- **检索快照**：`{snapshot['snapshot_id']}`"] if snapshot else []),
        "",
        "## 运行配置",
        "",
        f"- **Agent 模型模式**：`{manifest['model_mode']}`",
        f"- **检索模式**：`{manifest['retrieval']}`",
        f"- **每问全文段落上限**：{manifest['fulltext_paragraphs']}",
        f"- **运行时间**：{manifest['generated_at']}",
        "",
        "## 自动核验结果",
        "",
        "| 问题 | 工作流状态 | 全文证据 | 引用可定位 | 引用/摘录不一致 | "
        "无依据数值问题 | 核验通过 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in manifest["questions"]:
        check = item["machine"]
        lines.append(
            f"| {item['query_id']} | `{check['run_status']}` | "
            f"{'是' if check['all_evidence_from_pdf_corpus'] else '否'} | "
            f"{'是' if check['citations_exist_and_quotes_match'] else '否'} | "
            f"{check['invalid_citation_count'] + check['mismatched_citation_count']} | "
            f"{check['unsupported_numeric_issue_count']} | "
            f"{'是' if check['verification_passed'] else '否'} |"
        )
    lines.extend(
        [
            "",
            f"- **自动核验状态**：`{machine['status']}`",
            f"- **自动核验说明**：{machine['summary']}",
            f"- **人工复核状态**：{review_status}",
            "",
            "## 检索指标",
            "",
            "> **未计算 Hit@K、MRR 或 Recall@K。** 当前数据集只有五个验证问题，"
            "没有任何 `confirmed` 人工相关性标注，因此不存在可用于检索指标的真值。",
            "",
            "## 逐问题结果",
            "",
        ]
    )
    for item in manifest["questions"]:
        lines.extend(
            [
                f"### {item['query_id']}",
                "",
                f"**问题**：{item['question']}",
                "",
                f"- **Agent 回答文件**：`{item['markdown_report']}`",
                f"- **完整 JSON**：`{item['json_report']}`",
                "- **实际证据段落**："
                + (
                    "、".join(
                        f"`{paper['paper_id']}#{paragraph_id}`"
                        for paragraph_id in item["machine"]["evidence_paragraph_ids"]
                    )
                    or "无"
                ),
                f"- **核验范围**：`{item['machine']['verification_scope']}`",
                "- **错误类别**："
                + ("、".join(str(value) for value in item["machine"]["error_categories"]) or "无"),
                "",
            ]
        )
    if review_pending:
        lines.extend(
            [
                "## 人工复核",
                "",
                "复核时请逐条确认引用是否支持结论，检查遗漏的证据，并核对实验数值与原文条件。",
                "",
            ]
        )
    lines.extend(["## 文件边界", "", "- 自动核验：`machine_verification.json`"])
    if review_pending:
        lines.append(f"- 待人工填写的复核：`{_HUMAN_REVIEW_FILENAME}`")
    lines.append("- 运行与数据来源清单：`run_manifest.json` 与数据集目录中的 `acquisition.json`")
    return "\n".join(lines) + "\n"


async def run_real_validation(
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    paper_id: str | None = None,
    retrieval: str = "keyword",
    fulltext_paragraphs: int = 10,
    max_retries: int = 1,
    max_model_calls: int = 24,
    max_seconds: float = 120.0,
    model: ResearchModel | None = None,
    model_mode: str = "offline",
    settings: Settings | None = None,
    mode: str = "offline",
    human_review: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """逐条运行真实验证问题，输出报告与机器核验，按需生成人工复核模板。"""
    root = Path(dataset_dir).expanduser().resolve()
    output = Path(out_dir).expanduser().resolve()
    review_path = output / _HUMAN_REVIEW_FILENAME
    protected = [
        output / "real_validation_report.md",
        output / "machine_verification.json",
        output / "run_manifest.json",
    ]
    if human_review:
        protected.append(review_path)
    existing = [path.name for path in protected if path.exists()]
    if existing and not force:
        raise RealValidationError(
            f"输出目录已有验证结果 {existing}；如确认覆盖请显式使用 --force",
            category="output_exists",
        )

    dataset, validation = load_valid_dataset(root)
    record = _select_record(dataset, dataset_root=root, paper_id=paper_id)
    snapshot = CorpusSnapshot.from_documents([record.as_fulltext_document()])
    snapshot_metadata = snapshot.metadata()
    questions = list(dataset.queries)
    if not questions:
        raise RealValidationError(
            "真实数据集中没有验证问题",
            category="dataset_queries_missing",
        )
    requests: list[ResearchRequest] = []
    for query in questions:
        if _safe_query_filename(query.query_id).casefold() == review_path.stem.casefold():
            raise RealValidationError(
                f"问题 ID {query.query_id!r} 与人工复核模板文件名冲突",
                category="output_name_conflict",
            )
        request = ResearchRequest(
            query=query.text,
            mode=mode,
            retrieval=retrieval,
            fulltext="auto",
            fulltext_paragraphs=fulltext_paragraphs,
            max_papers=1,
            max_retries=max_retries,
            max_model_calls=max_model_calls,
            max_seconds=max_seconds,
        )
        requests.append(request)

    run_options = requests[0]
    if run_options.retrieval not in {"keyword", "bm25"}:
        raise RealValidationError(
            "阶段六最小验证支持 keyword 或 bm25；向量/混合模式需另行配置 BGE",
            category="unsupported_retrieval_mode",
        )
    paragraphs = run_options.fulltext_paragraphs
    if paragraphs is None or (type(paragraphs) is int and paragraphs < 1):
        raise RealValidationError(
            "fulltext_paragraphs 必须大于 0",
            category="invalid_workflow_config",
        )
    for request in requests:
        request.validate()

    app_settings = settings if settings is not None else Settings(_env_file=None)
    if model is not None:
        resolved_model_mode = model_mode
    elif run_options.mode == "live":
        config = app_settings.resolve()
        resolved_model_mode = f"live:{config.provider}/{config.model}"
    else:
        resolved_model_mode = "offline_deterministic"

    output.mkdir(parents=True, exist_ok=True)
    generated_at = _now()
    question_results: list[dict[str, Any]] = []
    human_records: list[dict[str, Any]] = []

    for query, request in zip(questions, requests, strict=True):
        markdown_path = output / f"{_safe_query_filename(query.query_id)}.md"
        json_path = output / f"{_safe_query_filename(query.query_id)}.json"
        try:
            execution = await execute_research(
                app_settings,
                request,
                model=model,
                repository_factory=lambda: FixedPaperRepository(record.paper),
                fulltext_factory=lambda: _seeded_fulltext_service(record, root),
            )
            result = execution.workflow
        except Exception as exc:
            reason = str(exc)[:1000]
            errors = [
                {
                    "node": "real_validation",
                    "category": "workflow_exception",
                    "error_type": type(exc).__name__,
                    "message": reason,
                }
            ]
            failed_state = build_initial_state(query.text, request_id=query.query_id)
            failed_state.update(status="failed", errors=errors)
            failed_state["final_report"] = render_failure_report(failed_state, reason=reason)
            result = WorkflowResult(
                request_id=query.query_id,
                status="failed",
                report_markdown=failed_state["final_report"],
                state=failed_state,
                errors=errors,
            )

        markdown_path.write_text(result.report_markdown, encoding="utf-8")
        _write_json(json_path, result.to_dict())
        check = _machine_check(
            result=result,
            record=record,
            expected_snapshot=snapshot,
            markdown_path=markdown_path,
            json_path=json_path,
        )
        question_results.append(
            {
                "query_id": query.query_id,
                "question": query.text,
                "category": query.category,
                "markdown_report": markdown_path.name,
                "json_report": json_path.name,
                "machine": check,
            }
        )
        if human_review:
            human_records.append(
                _render_human_record(
                    query=query,
                    state=result.state,
                    record=record,
                    run_status=result.status,
                )
            )

    all_ran = all(item["machine"]["run_succeeded"] for item in question_results)
    all_evidence = all(item["machine"]["all_evidence_from_pdf_corpus"] for item in question_results)
    all_citations_exist = all(
        item["machine"]["citations_exist_and_quotes_match"] for item in question_results
    )
    no_invalid_citations = all(
        item["machine"]["invalid_citation_count"] == 0
        and item["machine"]["mismatched_citation_count"] == 0
        for item in question_results
    )
    no_unsupported_numbers = all(
        item["machine"]["unsupported_numeric_issue_count"] == 0 for item in question_results
    )
    all_verification_passed = all(
        item["machine"]["verification_passed"] for item in question_results
    )
    machine_clean = (
        all_ran
        and all_evidence
        and all_citations_exist
        and no_unsupported_numbers
        and all_verification_passed
    )
    machine_status = "completed_clean" if machine_clean else "completed_with_issues"
    if not all_ran:
        machine_status = "incomplete"
    if all_ran and not no_invalid_citations:
        machine_status = "completed_with_citation_issues"

    human_review_status = "pending" if human_review else "not_requested"
    machine_summary = {
        "status": machine_status,
        "summary": (
            "所有问题均完成自动流程，且全文证据与引用摘录通过机械检查。"
            if machine_clean
            else "自动流程已执行，但至少一个问题未通过最终证据核验，或存在未完成运行、"
            "证据定位、引用一致性或数值问题。请查看逐问结果。"
        ),
        "question_count": len(question_results),
        "all_runs_succeeded": all_ran,
        "all_evidence_from_pdf_corpus": all_evidence,
        "all_citations_exist": all_citations_exist,
        "no_invalid_or_mismatched_citations": no_invalid_citations,
        "no_unsupported_numeric_issues": no_unsupported_numbers,
        "all_verification_passed": all_verification_passed,
        "verification_passed_question_count": sum(
            1 for item in question_results if item["machine"]["verification_passed"]
        ),
        "human_review_status": human_review_status,
    }
    machine_verification = {
        "schema_version": 1,
        "record_type": "machine_verification",
        "not_human_review": True,
        "generated_at": generated_at,
        "dataset_fingerprint": dataset.dataset_sha256,
        "paper_id": record.paper.paper_id,
        "retrieval_snapshot": snapshot_metadata,
        "metrics": {
            "status": "not_computed",
            "reason": (
                "The pilot dataset has no confirmed human relevance labels; "
                "Hit@K, MRR and Recall@K must not be reported."
            ),
        },
        "summary": machine_summary,
        "questions": question_results,
    }
    manifest = {
        "schema_version": 1,
        "classification": REAL_DATA_CLASSIFICATION,
        "generated_at": generated_at,
        "model_mode": resolved_model_mode,
        "retrieval": run_options.retrieval,
        "retrieval_snapshot": snapshot_metadata,
        "fulltext_paragraphs": fulltext_paragraphs,
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "path": str(root),
            "fingerprint": dataset.dataset_sha256,
            "validation": validation.model_dump(mode="json"),
            "license": dataset.license,
            "pdf_sha256": record.pdf_sha256,
            "parser": record.parser,
            "parser_version": record.parser_version,
            "parse_status": record.parse_status,
            "page_count": max(
                (paragraph.page_end for paragraph in record.paragraphs),
                default=0,
            ),
            "paragraph_count": len(record.paragraphs),
            "retrieved_at": record.retrieved_at,
        },
        "paper": record.paper.model_dump(mode="json"),
        "machine_summary": machine_summary,
        "questions": question_results,
    }

    _write_json(output / "machine_verification.json", machine_verification)
    if human_review:
        _write_json(
            review_path,
            _human_review_template(
                dataset=dataset,
                record=record,
                generated_at=generated_at,
                records=human_records,
            ),
        )
    _write_json(output / "run_manifest.json", manifest)
    (output / "real_validation_report.md").write_text(
        render_real_validation_markdown(manifest),
        encoding="utf-8",
    )
    return {
        "status": machine_status,
        "out_dir": str(output),
        "report_path": str(output / "real_validation_report.md"),
        "machine_verification_path": str(output / "machine_verification.json"),
        "human_review_template_path": str(review_path) if human_review else None,
        "run_manifest_path": str(output / "run_manifest.json"),
        "human_review_status": human_review_status,
        "metrics_status": "not_computed",
        "retrieval_snapshot": snapshot_metadata,
        "machine_summary": machine_summary,
        "questions": question_results,
    }


__all__ = [
    "DEFAULT_QUESTIONS",
    "REAL_DATA_CLASSIFICATION",
    "DatasetPdfFetcher",
    "FixedPaperRepository",
    "RealValidationError",
    "acquire_arxiv_paper",
    "default_validation_queries",
    "normalize_arxiv_id",
    "render_real_validation_markdown",
    "run_real_validation",
]
