"""向量检索与 FullTextService / 工作流的集成测试（离线）。"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import httpx
import pymupdf
import pytest

from researchpilot.documents import FullTextService, PdfFetcher
from researchpilot.embeddings import HashingEmbedding
from researchpilot.errors import HybridRetrievalError, RetrievalError
from researchpilot.graph.config import WorkflowConfig
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import run_research
from researchpilot.schemas import Paper
from researchpilot.vector_index import ParagraphIndex

PAGE_ONE = (
    "Abstract\n"
    "We study early smoke detection with a lightweight network.\n"
    "1 Introduction\n"
    "Smoke detection matters for fire safety and is widely studied.\n"
    "2 Method\n"
    "We combine MobileNetV3 with a temporal attention module for smoke detection."
)

PAGE_TWO = (
    "3 Experiments\n"
    "We evaluate on SmokeBench and report 94.2 percent accuracy on the test split.\n"
    "4 Conclusion\n"
    "The method is lightweight and works in real time on a single GPU."
)


def make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 550, 750), text, fontsize=10)
    data = document.tobytes()
    document.close()
    return data


PDF_BYTES = make_pdf([PAGE_ONE, PAGE_TWO])


def paper(paper_id: str, title: str, *, pdf: str = "https://example.test/paper.pdf") -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        year=2024,
        abstract="We report 94.2 percent accuracy on SmokeBench for smoke detection.",
        keywords=["smoke detection", "deep learning"],
        source_url=f"https://example.test/abs/{paper_id}",
        pdf_url=pdf,
    )


def service_with_index(tmp_path: Path, *, dim: int = 32) -> FullTextService:
    fetcher = PdfFetcher(
        cache_dir=tmp_path / "cache",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=PDF_BYTES))
        ),
        max_retries=0,
    )
    index = ParagraphIndex(HashingEmbedding(dimension=dim), storage_dir=tmp_path / "index")
    return FullTextService(fetcher, max_papers=5, index=index)


def test_prepare_builds_index_over_all_parsed_papers(tmp_path):
    service = service_with_index(tmp_path)
    papers = [paper("p1", "Smoke Detection A"), paper("p2", "Smoke Detection B")]
    service.prepare(papers)

    assert service.indexed_paragraphs == 10
    assert service.index is not None
    assert service.index.count == 10
    assert ParagraphIndex.has_snapshot_cache(tmp_path / "index")


def test_semantic_search_spans_papers(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])

    hits = service.semantic_search("smoke detection", top_k=6)
    assert {hit.paper_id for hit in hits} == {"p1", "p2"}


def test_semantic_search_can_be_limited_to_one_paper(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])

    hits = service.semantic_search("smoke detection", top_k=4, paper_ids=["p2"])
    assert hits
    assert all(hit.paper_id == "p2" for hit in hits)


def test_search_paragraphs_vector_mode_keeps_metadata(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A")])

    hits = service.search_paragraphs("p1", "smoke detection", limit=2, mode="vector")
    assert hits
    for hit in hits:
        assert hit.paper_id == "p1"
        assert hit.paragraph_id.startswith("p")
        assert hit.section
        assert hit.page_start >= 1
        assert hit.text


def test_keyword_search_ranks_matching_text_before_section_coverage(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A")])

    query = "test split"
    keyword_hits = service.search_paragraphs("p1", query, limit=1, mode="keyword")
    assert [hit.section for hit in keyword_hits] == ["experiments"]
    assert keyword_hits == service.search("p1", query, limit=1)
    assert [hit.section for hit in service.analysis_context("p1", query, limit=2)] == [
        "abstract",
        "experiments",
    ]


@pytest.mark.parametrize("mode", ["keyword", "bm25", "vector", "hybrid"])
def test_product_ranking_matches_shared_retriever_for_same_snapshot(tmp_path, mode):
    service = service_with_index(tmp_path)
    service.prepare([paper("p2", "B"), paper("p1", "A")])
    assert service.snapshot is not None
    shared = ParagraphRetriever(index=ParagraphIndex(HashingEmbedding(dimension=32)))
    shared.prepare(service.snapshot)

    query = "temporal attention smoke detection"
    expected = shared.search(query, mode=mode, top_k=3, paper_ids=["p2"])
    assert expected
    assert service.search_paragraphs("p2", query, limit=3, mode=mode) == expected


def test_replacing_a_snapshot_removes_previous_papers_from_product_retrieval(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])
    assert service.snapshot is not None
    original_id = service.snapshot.snapshot_id

    service.prepare([paper("p2", "B")])

    assert service.snapshot.snapshot_id != original_id
    assert service.document("p1") is None
    assert service.paragraphs("p1") == []
    assert not service.semantic_search("smoke detection", paper_ids=["p1"])
    assert {hit.paper_id for hit in service.hybrid_search("smoke detection")} == {"p2"}


def test_bm25_mode_works_without_vector_index(tmp_path):
    fetcher = PdfFetcher(
        cache_dir=tmp_path / "cache",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=PDF_BYTES))
        ),
        max_retries=0,
    )
    service = FullTextService(fetcher, max_papers=5)
    service.prepare([paper("p1", "A")])

    hits = service.search_paragraphs("p1", "temporal attention smoke", limit=3, mode="bm25")

    assert service.index is None
    assert hits
    assert all(hit.paper_id == "p1" for hit in hits)
    assert all(hit.paragraph_id.startswith("p") for hit in hits)


def test_bm25_and_vector_share_the_same_corpus_snapshot(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])

    assert service.bm25_index.count == service.index.count == service.indexed_paragraphs == 10
    assert service.bm25_indexed_paragraphs == 10
    bm25_keys = {(item.paper_id, item.paragraph_id) for item in service.bm25_index.paragraphs}
    vector_keys = {
        (item.paragraph.paper_id, item.paragraph.paragraph_id)
        for item in service.index.search("smoke", top_k=service.index.count)
    }
    assert bm25_keys == vector_keys


def test_hybrid_calls_both_routes_and_keeps_metadata(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])
    assert service.index is not None

    with (
        mock.patch.object(service.bm25_index, "search", wraps=service.bm25_index.search) as bm25,
        mock.patch.object(service.index, "search", wraps=service.index.search) as vector,
    ):
        hits = service.search_paragraphs(
            "p1", "temporal attention smoke detection", limit=4, mode="hybrid"
        )

    assert bm25.called
    assert vector.called
    assert bm25.call_args.kwargs["top_k"] == 20
    assert vector.call_args.kwargs["top_k"] == 20
    assert hits
    for hit in hits:
        assert hit.paper_id == "p1"
        assert hit.paragraph_id.startswith("p")
        assert hit.section
        assert hit.page_start >= 1
        assert hit.text


def test_hybrid_applies_filters_to_both_routes(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A"), paper("p2", "B")])

    hits = service.hybrid_search(
        "smoke detection",
        top_k=4,
        paper_ids=["p2"],
        sections=["method"],
    )

    assert hits
    assert all(hit.paper_id == "p2" for hit in hits)
    assert all(hit.section == "method" for hit in hits)


def test_hybrid_requires_a_vector_index(tmp_path):
    fetcher = PdfFetcher(
        cache_dir=tmp_path / "cache",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=PDF_BYTES))
        ),
        max_retries=0,
    )
    service = FullTextService(fetcher, max_papers=5)
    service.prepare([paper("p1", "A")])

    with pytest.raises(HybridRetrievalError):
        service.hybrid_search("smoke detection")


def test_vector_mode_without_index_raises_instead_of_returning_empty(tmp_path):
    fetcher = PdfFetcher(
        cache_dir=tmp_path / "cache",
        client=httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, content=PDF_BYTES))
        ),
        max_retries=0,
    )
    service = FullTextService(fetcher, max_papers=5)
    service.prepare([paper("p1", "A")])

    with pytest.raises(RetrievalError):
        service.search_paragraphs("p1", "smoke detection", mode="vector")


def test_bm25_route_failure_is_not_silently_empty(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([paper("p1", "A")])

    with (
        mock.patch.object(service.bm25_index, "search", side_effect=RuntimeError("boom")),
        pytest.raises(HybridRetrievalError),
    ):
        service.hybrid_search("smoke detection")


def test_hybrid_empty_corpus_returns_empty(tmp_path):
    service = service_with_index(tmp_path)
    service.prepare([])

    assert service.hybrid_search("smoke detection") == []


async def test_workflow_runs_with_vector_retrieval(tmp_path):
    service = service_with_index(tmp_path)
    result = await run_research(
        "How do temporal features improve wildfire smoke detection?",
        repository=MockPaperRepository([paper("p1", "Deep Learning for Smoke Detection")]),
        config=WorkflowConfig(retrieval="vector", max_retries=0),
        fulltext=service,
    )

    assert result.status in {"report_ready", "report_ready_with_issues"}
    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "fulltext"
    assert analysis["evidence_details"]
    assert "原文证据" in result.report_markdown


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
async def test_workflow_runs_with_bm25_and_hybrid_retrieval(tmp_path, mode):
    service = service_with_index(tmp_path)
    result = await run_research(
        "How do temporal features improve wildfire smoke detection?",
        repository=MockPaperRepository([paper("p1", "Deep Learning for Smoke Detection")]),
        config=WorkflowConfig(retrieval=mode, max_retries=0, rrf_k=60, retrieval_candidate_k=20),
        fulltext=service,
    )

    assert result.status in {"report_ready", "report_ready_with_issues"}
    analysis = result.state["paper_analyses"][0]
    assert analysis["analysis_basis"] == "fulltext"
    assert analysis["evidence_details"]
    assert "原文证据" in result.report_markdown


def test_cli_parses_retrieval_flags():
    from researchpilot.__main__ import _build_parser

    args = _build_parser().parse_args(
        [
            "research",
            "q",
            "--retrieval",
            "hybrid",
            "--top-k",
            "3",
            "--candidate-k",
            "12",
            "--rrf-k",
            "50",
            "--embedding-device",
            "cpu",
        ]
    )
    assert args.retrieval == "hybrid"
    assert args.top_k == 3
    assert args.candidate_k == 12
    assert args.rrf_k == 50
    assert args.embedding_device == "cpu"


@pytest.mark.parametrize("mode", ["keyword", "vector", "bm25", "hybrid"])
def test_settings_accepts_all_retrieval_modes(settings_factory, mode):
    assert settings_factory(retrieval_mode=mode).retrieval_mode == mode


@pytest.mark.parametrize("mode", ["keyword", "vector", "bm25", "hybrid"])
def test_workflow_config_accepts_all_retrieval_modes(mode):
    assert WorkflowConfig(retrieval=mode).retrieval == mode


def test_workflow_config_rejects_invalid_hybrid_parameters():
    with pytest.raises(ValueError):
        WorkflowConfig(retrieval="hybrid", rrf_k=-1)
    with pytest.raises(ValueError):
        WorkflowConfig(retrieval="hybrid", retrieval_candidate_k=0)


def test_settings_rejects_unknown_retrieval_mode(settings_factory):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        settings_factory(retrieval_mode="unknown")


@pytest.mark.parametrize("mode", ["keyword", "bm25"])
def test_cli_keyword_and_bm25_do_not_load_bge(monkeypatch, capsys, mode):
    import researchpilot.embeddings as embeddings

    class ExplodingEmbedding:
        def __init__(self, *args, **kwargs):
            raise AssertionError("keyword/bm25 模式不应初始化 BGE")

    monkeypatch.setattr(embeddings, "BGEEmbedding", ExplodingEmbedding)

    from researchpilot.__main__ import main

    assert (
        main(
            [
                "research",
                "smoke detection",
                "--retrieval",
                mode,
                "--fulltext",
                "off",
            ]
        )
        == 0
    )
