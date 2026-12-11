"""查询归一化与关键词相关性排序测试。"""

from __future__ import annotations

from researchpilot.retrieval import (
    MIN_COVERAGE,
    normalize_queries,
    normalize_query,
    rank_papers,
    score_paper,
    tokenize,
)
from researchpilot.schemas import Paper


def _paper(
    paper_id: str,
    title: str,
    *,
    year: int = 2024,
    abstract: str = "",
    keywords: list[str] | None = None,
) -> Paper:
    return Paper(
        paper_id=paper_id,
        title=title,
        year=year,
        abstract=abstract,
        keywords=keywords or [],
    )


def test_tokenize_handles_english_and_chinese():
    assert {"smoke", "detection"} <= tokenize("Smoke Detection")
    assert {"烟雾", "雾检", "检测"} <= tokenize("烟雾检测")


def test_tokenize_expands_known_cross_lingual_terms():
    terms = tokenize("深度学习")
    assert {"deep", "learning"} <= terms


def test_normalize_query_collapses_whitespace_and_punctuation():
    assert normalize_query("  deep   learning 。 ") == "deep learning"


def test_normalize_queries_deduplicates_by_term_set():
    queries = normalize_queries(["smoke detection", "detection smoke", "烟雾检测"])
    assert queries == ["smoke detection", "烟雾检测"]


def test_normalize_queries_limits_count():
    queries = normalize_queries(["a one", "b two", "c three", "d four", "e five"], limit=2)
    assert len(queries) == 2


def test_normalize_queries_prefers_topic_overlap():
    topic = "深度学习烟雾检测"
    queries = normalize_queries(
        [
            "protein folding benchmark",
            "smoke detection benchmark",
            "deep learning smoke detection",
        ],
        topic=topic,
    )
    assert queries[0] == "deep learning smoke detection"
    assert queries[-1] == "protein folding benchmark"


def test_normalize_queries_drops_empty_entries():
    assert normalize_queries(["   ", "。。", "real query"]) == ["real query"]


def test_title_hit_outranks_abstract_only_hit():
    title_paper = _paper("p1", "Smoke Detection with CNN")
    abstract_paper = _paper("p2", "Unrelated Title", abstract="We mention smoke detection once.")
    queries = ["smoke detection"]
    assert score_paper(title_paper, queries).score > score_paper(abstract_paper, queries).score


def test_rank_filters_by_year():
    papers = [
        _paper("old", "Deep Learning Smoke Detection", year=2019),
        _paper("new", "Deep Learning Smoke Detection", year=2024),
    ]
    ranked = rank_papers(papers, ["smoke detection"], year_from=2024, year_to=2026)
    assert [paper.paper_id for paper in ranked] == ["new"]


def test_rank_respects_limit():
    papers = [_paper(f"p{i}", f"Smoke Detection Study {i}") for i in range(5)]
    ranked = rank_papers(papers, ["smoke detection"], year_from=2024, year_to=2026, limit=3)
    assert len(ranked) == 3


def test_rank_deduplicates_identical_titles():
    papers = [
        _paper("a", "Smoke Detection Study"),
        _paper("b", "smoke   detection study"),
    ]
    ranked = rank_papers(papers, ["smoke detection"], year_from=2024, year_to=2026)
    assert len(ranked) == 1


def test_generic_term_alone_does_not_retrieve_unrelated_paper():
    survey = _paper(
        "survey",
        "A Survey of Video Understanding Benchmarks",
        abstract="We discuss evaluation protocols for action recognition.",
    )
    ranked = rank_papers([survey], ["smoke detection"], year_from=2024, year_to=2026)
    assert ranked == []


def test_rank_drops_papers_below_coverage_threshold():
    partial = _paper(
        "partial",
        "Unrelated Topic",
        abstract="smoke appears once in this otherwise unrelated abstract",
    )
    queries = ["deep learning smoke detection wildfire surveillance"]
    relevance = score_paper(partial, queries)
    assert relevance.coverage < MIN_COVERAGE
    assert rank_papers([partial], queries, year_from=2024, year_to=2026) == []


def test_empty_queries_return_no_papers():
    assert rank_papers([_paper("p", "Smoke Detection")], [], year_from=2024, year_to=2026) == []
