"""查询归一化与轻量相关性排序。

这是**可解释的关键词启发式**，不是语义检索：

* 英文按词、中文按二元组切分，并做极小范围的中英对照；
* 权重只有三个常量（标题 / 关键词 / 摘要），便于测试和解释；
* 排序结果不能用来断言"论文容易复现"，复现难度由独立 Agent 判断。

后续阶段用 BM25 / embedding 替换本模块时，只需保持 ``normalize_queries`` 与
``rank_papers`` 的签名不变。
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from researchpilot.schemas import Paper

#: 相关性权重：标题命中 > 关键词/分类命中 > 摘要命中。
WEIGHT_TITLE = 3.0
WEIGHT_KEYWORD = 2.0
WEIGHT_ABSTRACT = 1.0

#: 低于该分数或覆盖率的论文不进入候选集。
MIN_SCORE = 2.0
MIN_COVERAGE = 0.2

#: 一次检索最多使用多少条查询（过宽泛的查询会稀释相关性）。
MAX_QUERIES = 4

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LATIN = re.compile(r"[a-z0-9][a-z0-9\-_]{1,}")
_TRAILING = re.compile(r"[\s，,。.；;：:、!！?？\"'）)】\]]+$")
_LEADING = re.compile(r"^[\s\"'（(【\[]+")
_WHITESPACE = re.compile(r"\s+")

#: 极小的中英对照表，仅用于让同一批查询能匹配中英文论文标题。
#: 真实语义匹配应由后续的 embedding 承担，而不是扩充这张表。
_SYNONYMS: dict[str, str] = {
    "烟雾检测": "smoke detection",
    "深度学习": "deep learning",
    "轻量化": "lightweight",
    "视频": "video",
    "分割": "segmentation",
}

#: 通用词不应单独构成命中，否则"方法/研究"会把无关论文召回。
_STOP_TERMS: frozenset[str] = frozenset(
    {"方法", "研究", "分析", "论文", "复现", "实验", "结果", "基于", "一种", "本文"}
)


def _cjk_terms(text: str) -> set[str]:
    terms: set[str] = set()
    for run in _CJK_RUN.findall(text):
        if len(run) == 1:
            terms.add(run)
        else:
            terms.update(run[i : i + 2] for i in range(len(run) - 1))
    return terms


def tokenize(text: str, *, expand_synonyms: bool = True) -> set[str]:
    """把文本切成可比较的词项（英文词 + 中文二元组）。

    ``expand_synonyms`` 为 True 时额外加入少量中英对照词，用于跨语言打分；
    去重判断应使用 ``expand_synonyms=False``，否则语序不同但含义相同的查询
    会因为扩展词集合不同而漏判重复。
    """
    lowered = (text or "").lower()
    terms = set(_LATIN.findall(lowered)) | _cjk_terms(lowered)
    if expand_synonyms:
        for zh, en in _SYNONYMS.items():
            if zh in lowered:
                terms.update(_LATIN.findall(en))
            if en in lowered:
                terms.update(_cjk_terms(zh))
    return {term for term in terms if term.strip() and term not in _STOP_TERMS}


def normalize_query(text: str, *, limit: int = 200) -> str:
    """折叠空白、去掉首尾标点，得到稳定的查询文本。"""
    cleaned = _WHITESPACE.sub(" ", (text or "").strip())
    cleaned = _LEADING.sub("", cleaned)
    cleaned = _TRAILING.sub("", cleaned)
    return cleaned.strip()[:limit]


def normalize_queries(
    queries: Iterable[str], *, topic: str | None = None, limit: int = MAX_QUERIES
) -> list[str]:
    """归一化、按词项去重、按主题相关度排序并截断。

    排序是稳定排序：与主题共享词项越多的查询越靠前，其余保持原始顺序。
    """
    cleaned: list[tuple[str, frozenset[str]]] = []
    seen: set[frozenset[str]] = set()
    for raw in queries:
        text = normalize_query(raw)
        if not text:
            continue
        terms = frozenset(tokenize(text, expand_synonyms=False))
        if not terms or terms in seen:
            continue
        seen.add(terms)
        cleaned.append((text, terms))

    if topic:
        topic_terms = tokenize(topic)
        cleaned.sort(key=lambda item: -len(topic_terms & item[1]))
    return [text for text, _ in cleaned[: max(0, limit)]]


@dataclass(frozen=True, slots=True)
class Relevance:
    """一次评分的可解释明细。"""

    score: float
    coverage: float
    title_hits: int
    keyword_hits: int
    abstract_hits: int
    matched_terms: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "score": round(self.score, 2),
            "coverage": round(self.coverage, 3),
            "title_hits": self.title_hits,
            "keyword_hits": self.keyword_hits,
            "abstract_hits": self.abstract_hits,
            "matched_terms": list(self.matched_terms),
        }


def score_paper(paper: Paper, queries: Sequence[str]) -> Relevance:
    """按标题/关键词/摘要的命中情况给单篇论文打分。"""
    terms: set[str] = set()
    for query in queries:
        terms |= tokenize(query)
    if not terms:
        return Relevance(0.0, 0.0, 0, 0, 0, ())

    title_terms = tokenize(paper.title)
    keyword_terms = tokenize(" ".join([*paper.keywords, *paper.categories]))
    abstract_terms = tokenize(paper.abstract)

    title_hits = len(terms & title_terms)
    keyword_hits = len(terms & keyword_terms)
    abstract_hits = len(terms & abstract_terms)
    matched = terms & (title_terms | keyword_terms | abstract_terms)
    score = (
        WEIGHT_TITLE * title_hits + WEIGHT_KEYWORD * keyword_hits + WEIGHT_ABSTRACT * abstract_hits
    )
    return Relevance(
        score=score,
        coverage=len(matched) / len(terms),
        title_hits=title_hits,
        keyword_hits=keyword_hits,
        abstract_hits=abstract_hits,
        matched_terms=tuple(sorted(matched)),
    )


def rank_papers(
    papers: Iterable[Paper],
    queries: Sequence[str],
    *,
    year_from: int,
    year_to: int,
    limit: int = 10,
    min_score: float = MIN_SCORE,
    min_coverage: float = MIN_COVERAGE,
) -> list[Paper]:
    """年份过滤 + 相关性过滤 + 去重 + 排序。"""
    scored: list[tuple[Relevance, Paper]] = []
    for paper in papers:
        if not (year_from <= paper.year <= year_to):
            continue
        relevance = score_paper(paper, queries)
        if relevance.score < min_score or relevance.coverage < min_coverage:
            continue
        scored.append((relevance, paper))

    scored.sort(
        key=lambda item: (
            -item[0].score,
            -item[0].coverage,
            -item[1].year,
            item[1].paper_id,
        )
    )

    ranked: list[Paper] = []
    seen_ids: set[str] = set()
    seen_titles: set[str] = set()
    for _, paper in scored:
        paper_id = paper.paper_id.lower()
        title_key = " ".join(paper.title.lower().split())
        if paper_id in seen_ids or title_key in seen_titles:
            continue
        seen_ids.add(paper_id)
        seen_titles.add(title_key)
        ranked.append(paper)
        if len(ranked) >= max(0, limit):
            break
    return ranked
