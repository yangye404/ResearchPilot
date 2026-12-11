"""Reciprocal Rank Fusion（RRF）。

标准无权重形式：

    RRF_score(d) = Σ_i 1 / (k + rank_i(d))

其中 ``rank_i`` 从 1 开始，``k`` 是平滑常数（默认 60）。这里只使用排名，
不使用 BM25 原始分数或向量余弦相似度，因此两类分数不需要归一化，也不会因为
量纲不同而互相淹没。

去重键固定为 ``(paper_id, paragraph_id)``；同一段落出现在多路结果中时合并分数，
在同一路结果中重复出现时只计算第一次（最佳）排名。
如果同一键在不同路中对应不同的 ``PaperParagraph`` 对象，保留最先遇到的对象。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from researchpilot.schemas import PaperParagraph

#: 常用默认值；更大意味着更平滑、排名差异被压缩。
DEFAULT_RRF_K = 60


@dataclass(frozen=True, slots=True)
class FusedHit:
    """融合后的一个段落及其各路排名。"""

    paragraph: PaperParagraph
    score: float
    rank: int
    source_ranks: dict[str, int]

    @property
    def sources(self) -> tuple[str, ...]:
        return tuple(sorted(self.source_ranks))


def reciprocal_rank_fusion(
    rankings: Mapping[str, Sequence[PaperParagraph]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = 8,
) -> list[FusedHit]:
    """融合多路排名列表。

    * ``rankings`` 的键是检索路名称（例如 ``bm25`` / ``vector``）；
    * 相同 RRF 分数按“最佳单路排名更靠前”优先，再按
      ``(paper_id, paragraph_id)`` 升序，保证结果稳定；
    * 只被一路召回的段落照常保留，并只获得该路的贡献。
    """
    if k < 0:
        raise ValueError("RRF 常数 k 不能为负数")
    if top_k <= 0:
        return []

    scores: dict[tuple[str, str], float] = {}
    best_rank: dict[tuple[str, str], int] = {}
    source_ranks: dict[tuple[str, str], dict[str, int]] = {}
    paragraphs: dict[tuple[str, str], PaperParagraph] = {}

    for source, items in rankings.items():
        seen: set[tuple[str, str]] = set()
        rank = 0
        for paragraph in items:
            key = (paragraph.paper_id, paragraph.paragraph_id)
            if key in seen:
                continue
            seen.add(key)
            rank += 1
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            best_rank[key] = min(best_rank.get(key, rank), rank)
            source_ranks.setdefault(key, {})[source] = rank
            paragraphs.setdefault(key, paragraph)

    ordered = sorted(scores, key=lambda key: (-scores[key], best_rank[key], key))
    return [
        FusedHit(
            paragraph=paragraphs[key],
            score=scores[key],
            rank=position,
            source_ranks=dict(source_ranks[key]),
        )
        for position, key in enumerate(ordered[:top_k], start=1)
    ]


__all__ = ["DEFAULT_RRF_K", "FusedHit", "reciprocal_rank_fusion"]
