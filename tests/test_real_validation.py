"""阶段六真实论文验证流程的离线测试。

测试中的 PDF、arXiv 响应和论文元数据均为明确标记的夹具；它们只用于验证
失败分类、数据边界与报告流程，不代表真实论文结果。
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pymupdf
import pytest

from researchpilot import real_validation
from researchpilot.application import ResearchRequestError
from researchpilot.documents import FullTextService, PdfFetcher
from researchpilot.embeddings import HashingEmbedding
from researchpilot.errors import EvaluationDataError
from researchpilot.evaluation_data import EvaluationQuery, load_dataset, validate_dataset
from researchpilot.real_evaluation import run_real_evaluation
from researchpilot.real_validation import (
    DatasetPdfFetcher,
    FixedPaperRepository,
    RealValidationError,
    acquire_arxiv_paper,
    normalize_arxiv_id,
    run_real_validation,
)
from researchpilot.repositories import ArxivRepository
from researchpilot.vector_index import ParagraphIndex
from stage5_fixture import TEST_PAPER

FEED_HEADER = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<feed xmlns="http://www.w3.org/2005/Atom" '
    'xmlns:arxiv="http://arxiv.org/schemas/atom">'
    "<title>ArXiv Query Results</title>"
)

PAPER_ID = "2401.01234"
PDF_URL = f"https://arxiv.test/pdf/{PAPER_ID}v1"

PDF_TEXT = (
    "Abstract\n"
    "We propose a temporal smoke detector that combines convolutional features with "
    "temporal attention for early wildfire smoke recognition.\n"
    "1 Introduction\n"
    "Early smoke detection is important for fire safety, but small distant plumes remain "
    "difficult to recognize under low illumination.\n"
    "2 Method\n"
    "The model consumes three consecutive RGB frames and applies a shared MobileNetV3 "
    "encoder followed by temporal attention and a binary classification head.\n"
    "3 Experiments\n"
    "We evaluate the detector on SmokeBench using accuracy, precision, recall and F1, "
    "with a fixed 70/15/15 train validation test split.\n"
    "4 Results\n"
    "The detector reports 93.5 percent accuracy and 0.91 F1 on the SmokeBench test split.\n"
    "5 Conclusion\n"
    "The implementation does not report software versions, training time or dataset "
    "license details, so those reproduction conditions remain unknown."
)


def _feed(*, include_entry: bool = True) -> str:
    if not include_entry:
        return FEED_HEADER + "</feed>"
    entry = (
        "<entry>"
        f"<id>http://arxiv.org/abs/{PAPER_ID}v1</id>"
        "<published>2024-01-03T18:00:00Z</published>"
        "<updated>2024-01-03T18:00:00Z</updated>"
        "<title>Realistic Fixture for Temporal Smoke Detection</title>"
        "<summary>We study temporal smoke detection and evaluate a compact model.</summary>"
        "<author><name>Fixture Author</name></author>"
        '<arxiv:primary_category term="cs.CV" scheme="http://arxiv.org/schemas/atom"/>'
        '<category term="cs.CV"/>'
        f'<link href="https://arxiv.test/abs/{PAPER_ID}v1" rel="alternate" type="text/html"/>'
        f'<link title="pdf" href="{PDF_URL}" rel="related" type="application/pdf"/>'
        "</entry>"
    )
    return FEED_HEADER + entry + "</feed>"


def _pdf_bytes(*, text: str = PDF_TEXT) -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_textbox(
        pymupdf.Rect(50, 50, 550, 780),
        text,
        fontsize=10,
    )
    payload = document.tobytes()
    document.close()
    return payload


def _client(
    *,
    feed: str | None = None,
    pdf: bytes | None = None,
    pdf_status: int = 200,
) -> httpx.Client:
    payload = _pdf_bytes() if pdf is None else pdf
    response_text = _feed() if feed is None else feed

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/query"):
            return httpx.Response(200, text=response_text)
        if request.url.host == "arxiv.test":
            return httpx.Response(pdf_status, content=payload)
        return httpx.Response(404, text="unexpected URL")

    return httpx.Client(transport=httpx.MockTransport(handler))


def _acquire(
    tmp_path: Path,
    *,
    questions: list[EvaluationQuery] | None = None,
    client: httpx.Client | None = None,
) -> tuple[dict, httpx.Client]:
    shared = client or _client()
    dataset_dir = tmp_path / "dataset"
    repository = ArxivRepository(
        base_url="https://arxiv.test/api/query",
        client=shared,
        min_interval_s=0,
        sleep=lambda _seconds: None,
    )
    fetcher = PdfFetcher(cache_dir=tmp_path / "cache", client=shared, max_retries=0)
    result = acquire_arxiv_paper(
        dataset_dir,
        repository=repository,
        fetcher=fetcher,
        paper_id=PAPER_ID,
        license_note="Fixture-only test license; not a real paper license.",
        questions=questions,
    )
    return result, shared


def test_normalize_arxiv_id_accepts_common_forms():
    assert normalize_arxiv_id("2401.01234v2") == "2401.01234"
    assert normalize_arxiv_id("https://arxiv.org/abs/2401.01234v2") == "2401.01234"
    assert normalize_arxiv_id("arXiv:hep-th/9901001") == "hep-th/9901001"
    with pytest.raises(RealValidationError):
        normalize_arxiv_id("not-an-id")


def test_arxiv_get_uses_exact_id_list_and_returns_metadata():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, text=_feed())

    repository = ArxivRepository(
        base_url="https://arxiv.test/api/query",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        min_interval_s=0,
        sleep=lambda _seconds: None,
    )
    paper = repository.get(PAPER_ID)

    assert paper is not None
    assert paper.paper_id == PAPER_ID
    assert paper.is_simulated is False
    assert paper.source == "arxiv"
    assert captured[0].url.params["id_list"] == PAPER_ID


def test_acquisition_builds_real_dataset_and_pdf_hash(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()

    assert result["status"] == "ready"
    assert result["claim"] == "real_academic_paper"
    assert result["paper_id"] == PAPER_ID
    assert result["parse_status"] == "parsed"
    assert result["paragraph_count"] > 0
    assert result["dataset_fingerprint"]

    dataset = load_dataset(Path(result["dataset_dir"]))
    validation = validate_dataset(dataset)
    assert validation.valid is True
    assert validation.confirmed_label_count == 0
    assert len(dataset.queries) == 5
    assert all(not query.relevant for query in dataset.queries)
    assert dataset.papers[0].paper.is_simulated is False
    assert dataset.papers[0].pdf_sha256 == result["pdf_sha256"]

    provenance = json.loads(Path(result["provenance_path"]).read_text(encoding="utf-8"))
    assert provenance["pdf"]["sha256"] == result["pdf_sha256"]
    assert provenance["parser"]["version"]
    assert provenance["license"]["verified"] is False


def test_acquisition_records_metadata_not_found(tmp_path):
    client = _client(feed=_feed(include_entry=False))
    result, _ = _acquire(tmp_path, client=client)
    client.close()

    assert result["status"] == "not_found"
    assert result["errors"][0]["category"] == "paper_not_found"
    assert Path(result["provenance_path"]).is_file()


def test_acquisition_records_download_failure(tmp_path):
    client = _client(pdf_status=429)
    result, _ = _acquire(tmp_path, client=client)
    client.close()

    assert result["status"] == "download_failed"
    assert result["errors"][0]["stage"] == "pdf_download"
    assert result["errors"][0]["category"] == "http_error"
    assert not (Path(result["dataset_dir"]) / "corpus.jsonl").exists()


def test_acquisition_rejects_non_pdf_response_without_fabricating_corpus(tmp_path):
    client = _client(pdf=b"<html>not a pdf</html>", pdf_status=200)
    result, _ = _acquire(tmp_path, client=client)
    client.close()

    assert result["status"] == "download_failed"
    assert result["errors"][0]["category"] == "not_pdf"
    assert result["paragraph_count"] == 0


def test_empty_fulltext_is_recorded_as_failure_not_ready(tmp_path):
    client = _client(pdf=_pdf_bytes(text=""))
    result, _ = _acquire(tmp_path, client=client)
    client.close()

    assert result["status"] == "parse_empty_text"
    assert result["paragraph_count"] == 0
    assert result["validation"]["valid"] is False


def test_corrupt_pdf_is_recorded_as_parse_failure(tmp_path):
    corrupt = b"%PDF-1.4\n" + b"not a valid pdf body " * 20
    client = _client(pdf=corrupt)
    result, _ = _acquire(tmp_path, client=client)
    client.close()

    assert result["status"] == "parse_parse_failed"
    assert result["paragraph_count"] == 0


def test_pdf_hash_change_is_detected(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()

    pdf_path = next((Path(result["dataset_dir"]) / "pdfs").glob("*.pdf"))
    pdf_path.write_bytes(_pdf_bytes(text="A different valid PDF with changed content."))
    dataset = load_dataset(Path(result["dataset_dir"]))
    validation = validate_dataset(dataset)

    assert validation.valid is False
    assert any(issue.code == "pdf_hash_mismatch" for issue in validation.errors)


@pytest.mark.asyncio
async def test_real_run_outputs_reports_and_requested_human_review(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()
    output_dir = tmp_path / "reports"

    run = await run_real_validation(
        result["dataset_dir"],
        output_dir,
        retrieval="keyword",
        fulltext_paragraphs=5,
        human_review=True,
    )

    assert run["metrics_status"] == "not_computed"
    assert run["human_review_status"] == "pending"
    assert Path(run["report_path"]).is_file()
    assert Path(run["machine_verification_path"]).is_file()
    assert Path(run["human_review_template_path"]).is_file()
    assert len(run["questions"]) == 5

    machine = json.loads(Path(run["machine_verification_path"]).read_text(encoding="utf-8"))
    assert machine["not_human_review"] is True
    assert machine["metrics"]["status"] == "not_computed"
    assert all(item["machine"]["all_evidence_from_pdf_corpus"] for item in machine["questions"])
    assert all(item["machine"]["citations_exist_and_quotes_match"] for item in machine["questions"])
    assert all(
        item["machine"]["unsupported_numeric_issue_count"] == 0 for item in machine["questions"]
    )

    human = json.loads(Path(run["human_review_template_path"]).read_text(encoding="utf-8"))
    assert human["record_type"] == "human_review"
    assert human["review_status"] == "pending"
    assert human["reviewer"] is None
    assert all(record["citations_exist"] is None for record in human["records"])
    assert all(record["human_judgment"] is None for record in human["records"])
    assert all(record["actual_retrieved_paragraphs"] for record in human["records"])

    report = Path(run["report_path"]).read_text(encoding="utf-8")
    assert "real_academic_paper" in report
    assert "未计算 Hit@K" in report
    assert "人工复核状态" in report and "pending" in report
    first_report = output_dir / "q01-core-method.md"
    assert "本阶段未下载或解析 PDF 全文" not in first_report.read_text(encoding="utf-8")


async def test_real_run_defaults_to_machine_verification_only(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()
    output_dir = tmp_path / "reports"

    run = await run_real_validation(result["dataset_dir"], output_dir)

    assert run["human_review_status"] == "not_requested"
    assert run["human_review_template_path"] is None
    assert not (output_dir / "human_review.pending.json").exists()
    report = Path(run["report_path"]).read_text(encoding="utf-8")
    assert "自动核验结果" in report
    assert "human_review.pending.json" not in report
    manifest_text = Path(run["run_manifest_path"]).read_text(encoding="utf-8")
    assert "human_review.pending.json" not in manifest_text
    manifest = json.loads(manifest_text)
    machine = json.loads(Path(run["machine_verification_path"]).read_text(encoding="utf-8"))
    assert manifest["machine_summary"]["human_review_status"] == "not_requested"
    assert machine["summary"]["human_review_status"] == "not_requested"
    assert len(machine["questions"]) == 5
    for question in machine["questions"]:
        assert question["machine"]["claim_check_count"] > 0
        assert (
            question["machine"]["retrieval_snapshot_id"] == run["retrieval_snapshot"]["snapshot_id"]
        )
        question_result = json.loads(
            (output_dir / question["json_report"]).read_text(encoding="utf-8")
        )
        assert question_result["state"]["retrieval_snapshot"] == run["retrieval_snapshot"]
        claims = question_result["state"]["findings"]["papers"][0]["claims"]
        assert claims
        assert all(claim["verification"]["verdict"] for claim in claims)


def test_retrieval_and_offline_evaluation_share_the_parsed_pdf_snapshot(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()
    dataset_root = Path(result["dataset_dir"])
    dataset = load_dataset(dataset_root)
    record = dataset.papers[0]
    index_dir = tmp_path / "snapshots"
    service = FullTextService(
        DatasetPdfFetcher(dataset_root / record.pdf_path, expected_sha256=record.pdf_sha256),
        index=ParagraphIndex(HashingEmbedding(64), storage_dir=index_dir),
    )

    try:
        service.prepare([record.paper])
        evaluation = run_real_evaluation(dataset, HashingEmbedding(64), index_dir=index_dir)

        assert service.snapshot.metadata() == evaluation["retrieval_snapshot"]
        for question, evaluated in zip(dataset.queries, evaluation["queries"], strict=True):
            for mode in ("keyword", "bm25", "vector", "hybrid"):
                hits = service.search_paragraphs(
                    record.paper.paper_id, question.text, limit=5, mode=mode
                )
                assert [f"{hit.paper_id}#{hit.paragraph_id}" for hit in hits] == evaluated[
                    "strategies"
                ][mode]["ranked"]
    finally:
        service.close()


async def test_real_run_without_review_preserves_a_prior_template(tmp_path):
    query = EvaluationQuery(query_id="method", text="What is the method?", category="method")
    result, client = _acquire(tmp_path, questions=[query])
    client.close()
    output_dir = tmp_path / "reports"
    prior_run = await run_real_validation(result["dataset_dir"], output_dir, human_review=True)
    old_template = Path(prior_run["human_review_template_path"])
    review = json.loads(old_template.read_text(encoding="utf-8"))
    review["records"][0]["notes"] = "Notes from an earlier review."
    old_template.write_text(json.dumps(review, ensure_ascii=False), encoding="utf-8")
    original_template = old_template.read_bytes()

    run = await run_real_validation(result["dataset_dir"], output_dir, force=True)

    assert old_template.read_bytes() == original_template
    assert run["human_review_status"] == "not_requested"
    assert run["human_review_template_path"] is None
    assert old_template.name not in Path(run["report_path"]).read_text(encoding="utf-8")


async def test_real_run_query_filename_cannot_overwrite_review_notes(tmp_path):
    query = EvaluationQuery(
        query_id="Human_Review.Pending", text="What is the method?", category="method"
    )
    result, client = _acquire(tmp_path, questions=[query])
    client.close()
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    review_path = output_dir / "human_review.pending.json"
    review_notes = b'{"notes":"Earlier user notes."}'
    review_path.write_bytes(review_notes)

    with pytest.raises(RealValidationError) as error:
        await run_real_validation(result["dataset_dir"], output_dir, force=True)

    assert error.value.category == "output_name_conflict"
    assert review_path.read_bytes() == review_notes


async def test_real_run_validates_shared_options_before_creating_output(tmp_path):
    acquired, client = _acquire(tmp_path)
    client.close()
    output_dir = tmp_path / "reports"

    with pytest.raises(ResearchRequestError, match="模型调用预算"):
        await run_real_validation(acquired["dataset_dir"], output_dir, max_model_calls=0)

    assert not output_dir.exists()


async def test_real_run_records_timeout_and_continues_with_next_question(tmp_path):
    questions = [
        EvaluationQuery(query_id="q-first", text="What is the method?", category="method"),
        EvaluationQuery(query_id="q-second", text="Which dataset is used?", category="dataset"),
    ]
    acquired, client = _acquire(tmp_path, questions=questions)
    client.close()
    output_dir = tmp_path / "reports"

    class SlowModel:
        async def generate(self, request):
            await asyncio.sleep(1)
            raise AssertionError("模型调用应在工作流超时时取消")

    run = await run_real_validation(
        acquired["dataset_dir"], output_dir, max_seconds=0.1, model=SlowModel()
    )

    assert run["status"] == "incomplete"
    assert [row["query_id"] for row in run["questions"]] == ["q-first", "q-second"]
    for row in run["questions"]:
        assert row["machine"]["run_status"] == "timed_out"
        assert row["machine"]["error_categories"] == ["workflow_deadline"]
        assert "timed_out" in (output_dir / row["markdown_report"]).read_text(encoding="utf-8")


async def test_cancelling_real_run_preserves_reports_for_completed_questions(tmp_path, monkeypatch):
    questions = [
        EvaluationQuery(query_id="q-first", text="What is the method?", category="method"),
        EvaluationQuery(query_id="q-second", text="Which dataset is used?", category="dataset"),
    ]
    acquired, client = _acquire(tmp_path, questions=questions)
    client.close()
    output_dir = tmp_path / "reports"
    execute_research = real_validation.execute_research
    second_started = asyncio.Event()

    async def execute_with_paused_second_question(settings, request, **kwargs):
        if request.query == questions[1].text:
            second_started.set()
            await asyncio.Future()
        return await execute_research(settings, request, **kwargs)

    monkeypatch.setattr(real_validation, "execute_research", execute_with_paused_second_question)
    task = asyncio.create_task(run_real_validation(acquired["dataset_dir"], output_dir))
    try:
        await asyncio.wait_for(second_started.wait(), timeout=10)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    first = json.loads((output_dir / "q-first.json").read_text(encoding="utf-8"))
    assert first["status"] in {"report_ready", "report_ready_with_issues"}
    assert (output_dir / "q-first.md").is_file()
    assert not (output_dir / "q-second.json").exists()


@pytest.mark.asyncio
async def test_workflow_exception_is_reported_without_fake_results(tmp_path):
    question = EvaluationQuery(
        query_id="q-failure",
        text="What is the method?",
        category="method",
    )
    result, client = _acquire(tmp_path, questions=[question])
    client.close()

    class FailingModel:
        async def generate(self, request):
            raise RuntimeError("fixture model failure")

    run = await run_real_validation(
        result["dataset_dir"],
        tmp_path / "failure-report",
        model=FailingModel(),
        model_mode="test_fixture",
    )
    machine = json.loads(Path(run["machine_verification_path"]).read_text(encoding="utf-8"))

    assert run["status"] == "incomplete"
    assert machine["questions"][0]["machine"]["run_succeeded"] is False
    assert machine["questions"][0]["machine"]["evidence_paragraph_ids"] == []


def test_fixture_paper_is_rejected_as_non_real():
    with pytest.raises(RealValidationError, match=r"模拟|夹具"):
        FixedPaperRepository(TEST_PAPER)


def test_run_refuses_to_reuse_existing_output_without_force(tmp_path):
    result, client = _acquire(tmp_path)
    client.close()
    output_dir = tmp_path / "reports"
    output_dir.mkdir()
    (output_dir / "run_manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(RealValidationError, match="--force"):
        asyncio.run(run_real_validation(result["dataset_dir"], output_dir))


def test_invalid_dataset_hash_blocks_run_before_workflow(tmp_path):
    result, client = _acquire(
        tmp_path,
        questions=[
            EvaluationQuery(
                query_id="q-hash",
                text="What is the method?",
                category="method",
            )
        ],
    )
    client.close()
    pdf_path = next((Path(result["dataset_dir"]) / "pdfs").glob("*.pdf"))
    pdf_path.write_bytes(_pdf_bytes(text="Changed PDF content for hash mismatch."))

    with pytest.raises(EvaluationDataError, match="SHA-256"):
        asyncio.run(run_real_validation(result["dataset_dir"], tmp_path / "reports"))
