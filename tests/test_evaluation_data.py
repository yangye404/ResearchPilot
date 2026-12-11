"""真实评估数据加载与校验测试。"""

from __future__ import annotations

import hashlib
import json

import pytest

from evaluation_helpers import (
    default_papers,
    default_queries,
    paper_record,
    paragraph_record,
    query_record,
    write_dataset,
)
from researchpilot.errors import EvaluationDataError
from researchpilot.evaluation_data import (
    evaluation_paper_from_document,
    load_dataset,
    validate_dataset,
)
from researchpilot.schemas import FullTextDocument, Paper, PaperParagraph


def test_loads_valid_dataset_and_records_fingerprints(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    validation = validate_dataset(dataset)

    assert validation.valid
    assert validation.paragraph_count == 7
    assert validation.confirmed_label_count == 5
    assert validation.candidate_label_count == 1
    assert len(dataset.dataset_sha256) == 64
    assert len(dataset.corpus_sha256) == 64
    assert len(dataset.queries_sha256) == 64
    assert dataset.dataset_sha256 != dataset.corpus_sha256


def test_build_evaluation_record_from_parsed_document():
    paper = Paper(
        paper_id="doc-paper",
        title="Test-only parsed document",
        year=2024,
        source="test-fixture",
        is_simulated=False,
    )
    document = FullTextDocument(
        paper_id="doc-paper",
        status="parsed",
        paragraphs=[
            PaperParagraph(
                paper_id="doc-paper",
                paragraph_id="p0001",
                section="abstract",
                page_start=1,
                page_end=1,
                text="A parsed paragraph from the existing parser.",
            )
        ],
    )

    record = evaluation_paper_from_document(
        paper,
        document,
        pdf_sha256="a" * 64,
        license="test fixture",
    )

    assert record.parse_status == "parsed"
    assert record.paragraphs == document.paragraphs
    assert record.parser == "pymupdf"


def test_build_evaluation_record_maps_unavailable_document():
    paper = Paper(
        paper_id="doc-paper",
        title="Test-only unavailable document",
        year=2024,
        source="test-fixture",
        is_simulated=False,
    )
    document = FullTextDocument(
        paper_id="doc-paper",
        status="download_failed",
        message="HTTP 503",
    )

    record = evaluation_paper_from_document(
        paper,
        document,
        pdf_sha256="a" * 64,
        license="test fixture",
    )

    assert record.parse_status == "unavailable"
    assert record.parse_message == "HTTP 503"
    assert record.paragraphs == []


def test_build_evaluation_record_rejects_simulated_paper():
    paper = Paper(
        paper_id="mock-paper",
        title="Mock paper",
        year=2024,
        source="mock",
        is_simulated=True,
    )
    document = FullTextDocument(paper_id="mock-paper", status="parsed")

    with pytest.raises(EvaluationDataError):
        evaluation_paper_from_document(
            paper,
            document,
            pdf_sha256="a" * 64,
            license="not allowed",
        )


def test_dataset_fingerprint_changes_with_content(tmp_path):
    first = load_dataset(write_dataset(tmp_path / "first"))
    second_papers = default_papers()
    second_papers[0]["paragraphs"][0]["text"] += " Extra sentence."
    second = load_dataset(write_dataset(tmp_path / "second", papers=second_papers))

    assert first.dataset_sha256 != second.dataset_sha256


def test_loads_single_json_bundle(tmp_path):
    bundle = tmp_path / "bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "manifest": {"name": "bundle", "version": "2"},
                "papers": default_papers(),
                "queries": default_queries(),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    dataset = load_dataset(bundle)
    assert dataset.name == "bundle"
    assert dataset.version == "2"
    assert len(dataset.papers) == 3
    assert len(dataset.queries) == 5


def test_bundle_without_manifest_uses_file_stem(tmp_path):
    bundle = tmp_path / "implicit-name.json"
    bundle.write_text(
        json.dumps(
            {"papers": default_papers(), "queries": default_queries()},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    dataset = load_dataset(bundle)
    assert dataset.name == "implicit-name"


def test_missing_dataset_path_raises(tmp_path):
    with pytest.raises(EvaluationDataError):
        load_dataset(tmp_path / "missing")


def test_manifest_path_traversal_is_rejected(tmp_path):
    dataset_dir = write_dataset(
        tmp_path / "data",
        manifest={"name": "bad", "corpus_file": "../outside.jsonl"},
    )
    with pytest.raises(EvaluationDataError):
        load_dataset(dataset_dir)


def test_duplicate_query_id_is_an_error(tmp_path):
    queries = default_queries()
    queries.append(dict(queries[0]))
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert not validation.valid
    assert any(issue.code == "duplicate_query_id" for issue in validation.errors)


def test_duplicate_paper_id_is_an_error(tmp_path):
    papers = default_papers()
    papers.append(paper_record("test-paper-a", []))
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "duplicate_paper_id" for issue in validation.errors)


def test_missing_source_url_is_an_error(tmp_path):
    papers = default_papers()
    papers[0]["paper"]["source_url"] = ""
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "missing_source_url" for issue in validation.errors)


def test_duplicate_query_text_is_a_warning(tmp_path):
    queries = default_queries()
    queries[1]["text"] = queries[0]["text"]
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert validation.valid
    assert any(issue.code == "duplicate_query_text" for issue in validation.warnings)


def test_unknown_relevance_paragraph_is_an_error(tmp_path):
    queries = default_queries()
    queries[0]["relevant"][0]["paragraph_id"] = "p9999"
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert not validation.valid
    assert any(issue.code == "unknown_relevance_paragraph" for issue in validation.errors)


def test_unknown_relevance_paper_is_an_error(tmp_path):
    queries = default_queries()
    queries[0]["relevant"][0]["paper_id"] = "missing-paper"
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert not validation.valid
    assert any(issue.code == "unknown_relevance_paper" for issue in validation.errors)


def test_duplicate_relevance_label_is_an_error(tmp_path):
    queries = default_queries()
    queries[0]["relevant"].append(dict(queries[0]["relevant"][0]))
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert not validation.valid
    assert any(issue.code == "duplicate_relevance_label" for issue in validation.errors)


def test_duplicate_paragraph_id_is_an_error(tmp_path):
    papers = default_papers()
    papers[0]["paragraphs"].append(dict(papers[0]["paragraphs"][0]))
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "duplicate_paragraph_id" for issue in validation.errors)


def test_empty_paragraph_text_is_an_error(tmp_path):
    papers = default_papers()
    papers[0]["paragraphs"][0]["text"] = "   "
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "empty_paragraph_text" for issue in validation.errors)


def test_invalid_page_range_is_an_error(tmp_path):
    papers = default_papers()
    papers[0]["paragraphs"][0]["page_start"] = 5
    papers[0]["paragraphs"][0]["page_end"] = 3
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "invalid_page_range" for issue in validation.errors)


def test_duplicate_paragraph_text_is_a_warning(tmp_path):
    papers = default_papers()
    papers[0]["paragraphs"][1]["text"] = papers[0]["paragraphs"][0]["text"]
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert validation.valid
    assert any(issue.code == "duplicate_paragraph_text" for issue in validation.warnings)


def test_duplicate_paragraph_text_across_papers_is_a_warning(tmp_path):
    papers = default_papers()
    papers[1]["paragraphs"][0]["text"] = papers[0]["paragraphs"][0]["text"]
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert validation.valid
    assert any(
        issue.code == "duplicate_paragraph_text_across_papers" for issue in validation.warnings
    )


def test_paper_without_paragraphs_is_a_warning(tmp_path):
    papers = default_papers()
    papers.append(paper_record("test-paper-empty", []))
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert validation.valid
    assert "test-paper-empty" in validation.papers_without_paragraphs
    assert any(issue.code == "paper_without_paragraphs" for issue in validation.warnings)


def test_parse_failed_paper_is_reported_separately(tmp_path):
    papers = default_papers()
    failed = paper_record("test-paper-failed", [])
    failed["parse_status"] = "parse_failed"
    papers.append(failed)
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert validation.valid
    assert "test-paper-failed" in validation.parse_failures
    assert any(issue.code == "paper_parse_failed" for issue in validation.warnings)


def test_unavailable_paper_is_reported_separately(tmp_path):
    papers = default_papers()
    unavailable = paper_record("test-paper-unavailable", [])
    unavailable["parse_status"] = "unavailable"
    papers.append(unavailable)
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert validation.valid
    assert "test-paper-unavailable" in validation.unavailable_papers
    assert any(issue.code == "paper_unavailable" for issue in validation.warnings)


def test_parse_status_with_paragraphs_is_an_error(tmp_path):
    papers = default_papers()
    papers[0]["parse_status"] = "parse_failed"
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=papers)))

    assert not validation.valid
    assert any(issue.code == "parse_status_paragraph_conflict" for issue in validation.errors)


def test_candidate_only_query_is_unscored(tmp_path):
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data")))

    assert "q-candidate-only" in validation.unscored_query_ids
    assert any(issue.code == "query_without_confirmed_relevance" for issue in validation.warnings)


def test_empty_corpus_is_an_error(tmp_path):
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", papers=[])))

    assert not validation.valid
    assert any(issue.code == "empty_corpus" for issue in validation.errors)


def test_empty_queries_is_an_error(tmp_path):
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=[])))

    assert not validation.valid
    assert any(issue.code == "empty_queries" for issue in validation.errors)


def test_whitespace_only_query_is_an_error(tmp_path):
    queries = default_queries()
    queries[0]["text"] = "   "
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert not validation.valid
    assert any(issue.code == "empty_query_text" for issue in validation.errors)


def test_missing_pdf_file_is_a_warning(tmp_path):
    dataset_dir = write_dataset(
        tmp_path / "data",
        papers=[
            paper_record(
                "test-paper-pdf",
                [paragraph_record("test-paper-pdf", "p0001", "Parsed paragraph.")],
                pdf_path="pdfs/missing.pdf",
            )
        ],
        queries=[
            query_record(
                "q-pdf",
                "parsed paragraph",
                "method",
                [("test-paper-pdf", "p0001", "confirmed")],
            )
        ],
    )

    validation = validate_dataset(load_dataset(dataset_dir))

    assert validation.valid
    assert any(issue.code == "pdf_file_missing" for issue in validation.warnings)


def test_pdf_hash_mismatch_is_an_error(tmp_path):
    dataset_dir = write_dataset(
        tmp_path / "data",
        papers=[
            paper_record(
                "test-paper-pdf",
                [paragraph_record("test-paper-pdf", "p0001", "Parsed paragraph.")],
                pdf_path="pdfs/paper.pdf",
                pdf_sha256="0" * 64,
            )
        ],
        queries=[
            query_record(
                "q-pdf",
                "parsed paragraph",
                "method",
                [("test-paper-pdf", "p0001", "confirmed")],
            )
        ],
    )
    (dataset_dir / "pdfs").mkdir()
    (dataset_dir / "pdfs" / "paper.pdf").write_bytes(b"%PDF-1.4 test fixture")

    validation = validate_dataset(load_dataset(dataset_dir))

    assert not validation.valid
    assert any(issue.code == "pdf_hash_mismatch" for issue in validation.errors)


def test_pdf_hash_match_is_accepted(tmp_path):
    payload = b"%PDF-1.4 test fixture"
    digest = hashlib.sha256(payload).hexdigest()
    dataset_dir = write_dataset(
        tmp_path / "data",
        papers=[
            paper_record(
                "test-paper-pdf",
                [paragraph_record("test-paper-pdf", "p0001", "Parsed paragraph.")],
                pdf_path="pdfs/paper.pdf",
                pdf_sha256=digest,
            )
        ],
        queries=[
            query_record(
                "q-pdf",
                "parsed paragraph",
                "method",
                [("test-paper-pdf", "p0001", "confirmed")],
            )
        ],
    )
    (dataset_dir / "pdfs").mkdir()
    (dataset_dir / "pdfs" / "paper.pdf").write_bytes(payload)

    validation = validate_dataset(load_dataset(dataset_dir))

    assert validation.valid


def test_simulated_paper_is_rejected(tmp_path):
    papers = default_papers()
    papers[0]["paper"]["is_simulated"] = True
    with pytest.raises(EvaluationDataError):
        load_dataset(write_dataset(tmp_path / "data", papers=papers))


def test_query_without_any_relevance_is_a_warning(tmp_path):
    queries = default_queries()
    queries[0]["relevant"] = []
    validation = validate_dataset(load_dataset(write_dataset(tmp_path / "data", queries=queries)))

    assert validation.valid
    assert any(issue.code == "query_without_relevance" for issue in validation.warnings)
    assert "q-method" in validation.unscored_query_ids
