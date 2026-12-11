"""A4-A7：模拟论文检索、去重、年份过滤与空结果。"""

from __future__ import annotations

from researchpilot.repositories import MOCK_PAPERS, SIMULATED_DATA_NOTE, MockPaperRepository


def test_search_finds_relevant_papers_in_range():
    repo = MockPaperRepository()
    hits = repo.search(["深度学习烟雾检测"], year_from=2024, year_to=2026)
    ids = [paper.paper_id for paper in hits]
    assert ids
    assert "mock-smoke-2024-01" in ids
    assert "mock-smoke-2025-02" in ids


def test_search_excludes_out_of_range_paper():
    repo = MockPaperRepository()
    hits = repo.search(["smoke"], year_from=2024, year_to=2026)
    assert all(paper.year >= 2024 for paper in hits)
    assert "mock-smoke-2019-04" not in {paper.paper_id for paper in hits}


def test_search_deduplicates_across_queries():
    repo = MockPaperRepository()
    hits = repo.search(
        ["深度学习烟雾检测", "烟雾检测", "smoke detection"],
        year_from=2024,
        year_to=2026,
    )
    ids = [paper.paper_id for paper in hits]
    assert len(ids) == len(set(ids))


def test_search_returns_empty_for_unrelated_topic():
    repo = MockPaperRepository()
    assert repo.search(["量子纠缠与拓扑绝缘体"], year_from=2024, year_to=2026) == []


def test_search_excludes_negative_control_papers():
    repo = MockPaperRepository()
    ids = {
        paper.paper_id for paper in repo.search(["深度学习烟雾检测"], year_from=2024, year_to=2026)
    }
    assert "mock-protein-2024-06" not in ids
    assert "mock-vision-2024-05" not in ids


def test_results_keep_source_metadata_and_simulation_flag():
    repo = MockPaperRepository()
    paper = repo.search(["smoke"], year_from=2024, year_to=2026)[0]
    assert paper.source_url.startswith("https://example.invalid/")
    assert paper.is_simulated is True


def test_dataset_is_explicitly_marked_as_simulated():
    assert all(paper.is_simulated for paper in MOCK_PAPERS)
    assert "模拟" in SIMULATED_DATA_NOTE
    assert "example.invalid" in SIMULATED_DATA_NOTE


def test_get_returns_none_for_unknown_id():
    assert MockPaperRepository().get("does-not-exist") is None
