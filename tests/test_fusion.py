"""Reciprocal Rank Fusion 的离线测试。"""

from __future__ import annotations

import pytest

from researchpilot.fusion import reciprocal_rank_fusion
from researchpilot.schemas import PaperParagraph


def paragraph(paper_id: str, paragraph_id: str, text: str = "text") -> PaperParagraph:
    return PaperParagraph(
        paper_id=paper_id,
        paragraph_id=paragraph_id,
        section="method",
        page_start=1,
        page_end=1,
        text=text,
    )


def test_standard_formula_and_ranks_start_at_one():
    first = paragraph("a", "p1")
    second = paragraph("b", "p1")

    fused = reciprocal_rank_fusion(
        {"bm25": [first, second], "vector": [second, first]},
        k=60,
        top_k=2,
    )

    by_key = {(hit.paragraph.paper_id, hit.paragraph.paragraph_id): hit for hit in fused}
    assert by_key[("a", "p1")].score == pytest.approx(1 / 61 + 1 / 62)
    assert by_key[("b", "p1")].score == pytest.approx(1 / 61 + 1 / 62)
    assert by_key[("a", "p1")].source_ranks == {"bm25": 1, "vector": 2}
    assert by_key[("b", "p1")].source_ranks == {"bm25": 2, "vector": 1}
    assert by_key[("a", "p1")].rank == 1


def test_common_hit_is_merged_without_duplication():
    shared = paragraph("a", "p1")
    only_bm25 = paragraph("b", "p1")

    fused = reciprocal_rank_fusion(
        {"bm25": [shared, only_bm25], "vector": [shared]},
        top_k=10,
    )

    assert len(fused) == 2
    assert fused[0].paragraph is shared
    assert fused[0].source_ranks == {"bm25": 1, "vector": 1}


def test_single_route_hits_are_kept():
    only_bm25 = paragraph("a", "p1")
    only_vector = paragraph("b", "p1")

    fused = reciprocal_rank_fusion(
        {"bm25": [only_bm25], "vector": [only_vector]},
        k=60,
        top_k=4,
    )

    assert {hit.paragraph.paper_id for hit in fused} == {"a", "b"}
    assert all(hit.score == pytest.approx(1 / 61) for hit in fused)


def test_empty_inputs_are_handled():
    assert reciprocal_rank_fusion({}) == []
    assert reciprocal_rank_fusion({"bm25": [], "vector": []}) == []

    item = paragraph("a", "p1")
    fused = reciprocal_rank_fusion({"bm25": [item], "vector": []}, top_k=3)
    assert len(fused) == 1
    assert fused[0].source_ranks == {"bm25": 1}


def test_duplicate_entries_in_one_route_do_not_gain_extra_score():
    first = paragraph("a", "p1")
    second = paragraph("b", "p1")

    fused = reciprocal_rank_fusion(
        {"bm25": [first, first, second]},
        k=60,
        top_k=2,
    )

    assert len(fused) == 2
    assert fused[0].score == pytest.approx(1 / 61)
    assert fused[1].score == pytest.approx(1 / 62)
    assert fused[0].source_ranks == {"bm25": 1}
    assert fused[1].source_ranks == {"bm25": 2}


def test_ties_are_broken_by_best_rank_then_stable_key():
    first = paragraph("a", "p1")
    second = paragraph("b", "p1")

    fused = reciprocal_rank_fusion(
        {"bm25": [first, second], "vector": [second, first]},
        k=60,
        top_k=2,
    )

    assert [hit.paragraph.paper_id for hit in fused] == ["a", "b"]


def test_top_k_is_applied():
    items = [paragraph(f"p{i}", "p1") for i in range(4)]
    fused = reciprocal_rank_fusion({"bm25": items}, k=60, top_k=2)

    assert len(fused) == 2
    assert [hit.paragraph.paper_id for hit in fused] == ["p0", "p1"]


def test_expected_order_for_different_rank_combinations():
    two_second_places = paragraph("b", "p1")
    first_and_fourth = paragraph("a", "p1")
    filler_one = paragraph("x", "p1")
    filler_two = paragraph("y", "p1")

    # b: 1/62 + 1/62 = 0.032258...
    # a: 1/61 + 1/64 = 0.031913...
    fused = reciprocal_rank_fusion(
        {
            "bm25": [first_and_fourth, two_second_places],
            "vector": [filler_one, two_second_places, filler_two, first_and_fourth],
        },
        k=60,
        top_k=2,
    )

    assert fused[0].paragraph is two_second_places
    assert fused[0].source_ranks == {"bm25": 2, "vector": 2}
    assert fused[1].paragraph is first_and_fourth
    assert fused[1].source_ranks == {"bm25": 1, "vector": 4}


def test_invalid_values_are_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({}, k=-1)
    assert reciprocal_rank_fusion({}, top_k=0) == []
