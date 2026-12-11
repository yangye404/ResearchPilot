"""BM25 段落检索的离线测试。"""

from __future__ import annotations

import pytest

from researchpilot.bm25 import BM25Index, tokenize_bm25
from researchpilot.schemas import PaperParagraph


def paragraph(
    paper_id: str,
    paragraph_id: str,
    section: str,
    page: int,
    text: str,
) -> PaperParagraph:
    return PaperParagraph(
        paper_id=paper_id,
        paragraph_id=paragraph_id,
        section=section,
        page_start=page,
        page_end=page + 1,
        text=text,
    )


CORPUS = [
    paragraph(
        "paper-a",
        "p0001",
        "abstract",
        1,
        "We detect wildfire smoke in surveillance video using a light-weight network.",
    ),
    paragraph(
        "paper-a",
        "p0002",
        "method",
        3,
        "A temporal attention module aggregates consecutive frames for slow moving smoke plumes.",
    ),
    paragraph(
        "paper-b",
        "p0001",
        "results",
        6,
        "The detector reaches 94.2 percent accuracy at 12 frames per second.",
    ),
    paragraph(
        "paper-c",
        "p0001",
        "method",
        2,
        "We quantize the backbone to int8 and prune channels for embedded GPUs.",
    ),
    paragraph(
        "paper-c",
        "p0002",
        "discussion",
        4,
        "Quantization improves latency but reduces recall on small plumes.",
    ),
]


def test_tokenizer_normalizes_case_and_common_words():
    assert tokenize_bm25("The SMOKE, detection!") == ["smoke", "detection"]


def test_tokenizer_handles_hyphens_abbreviations_and_numbers():
    assert {"light-weight", "light", "weight", "lightweight"} <= set(tokenize_bm25("light-weight"))
    assert {"u-net", "u", "net", "unet"} <= set(tokenize_bm25("U-Net"))
    assert {"94.2", "int8", "v1.5"} <= set(tokenize_bm25("94.2 int8 v1.5"))
    assert "usa" in tokenize_bm25("U.S.A.")


def test_search_ranks_exact_technical_terms_first():
    index = BM25Index()
    index.sync(CORPUS)

    hits = index.search("temporal attention smoke")

    assert hits
    assert hits[0].paragraph.paper_id == "paper-a"
    assert hits[0].paragraph.paragraph_id == "p0002"
    assert hits[0].rank == 1
    assert hits[0].score > 0


def test_search_spans_multiple_papers():
    index = BM25Index()
    index.sync(CORPUS)

    hits = index.search("smoke accuracy plumes", top_k=5)

    assert {"paper-a", "paper-b"} <= {hit.paragraph.paper_id for hit in hits}


def test_search_filters_by_paper_and_section():
    index = BM25Index()
    index.sync(CORPUS)

    by_paper = index.search("smoke accuracy", top_k=5, paper_ids=["paper-b"])
    by_section = index.search("smoke accuracy", top_k=5, sections=["method"])

    assert by_paper
    assert all(hit.paragraph.paper_id == "paper-b" for hit in by_paper)
    assert by_section
    assert all(hit.paragraph.section == "method" for hit in by_section)


def test_empty_query_and_empty_index_return_empty():
    index = BM25Index()
    index.sync([])
    assert index.search("smoke") == []
    assert index.search("") == []
    assert index.search("the and of") == []

    index.sync(CORPUS)
    assert index.search("") == []
    assert index.search("automobile") == []


def test_duplicate_keys_are_collapsed_and_last_text_wins():
    first = paragraph("p", "p0001", "method", 1, "first smoke detector")
    second = paragraph("p", "p0001", "results", 2, "second smoke detector")
    index = BM25Index()

    assert index.sync([first, second]) == 1
    hits = index.search("second")

    assert len(hits) == 1
    assert hits[0].paragraph.text == "second smoke detector"
    assert hits[0].paragraph.section == "results"


def test_hit_preserves_original_paragraph_metadata():
    index = BM25Index()
    index.sync(CORPUS)

    hit = index.search("quantize int8 embedded")[0]

    assert hit.paragraph.paper_id == "paper-c"
    assert hit.paragraph.paragraph_id == "p0001"
    assert hit.paragraph.section == "method"
    assert hit.paragraph.page_start == 2
    assert hit.paragraph.page_end == 3
    assert "int8" in hit.paragraph.text


def test_top_k_limits_results():
    index = BM25Index()
    index.sync(CORPUS)

    assert len(index.search("smoke", top_k=1)) == 1
    assert len(index.search("smoke", top_k=2)) == 2
    assert index.search("smoke", top_k=0) == []


def test_bm25_does_not_understand_synonyms():
    index = BM25Index()
    index.sync(CORPUS)

    # 这是刻意记录的局限：BM25 只匹配词项，不理解 automobile/car 的同义关系。
    assert index.search("automobile") == []


def test_invalid_parameters_are_rejected():
    with pytest.raises(ValueError):
        BM25Index(k1=-1)
    with pytest.raises(ValueError):
        BM25Index(b=1.5)
