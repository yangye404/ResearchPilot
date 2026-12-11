"""基于 ``rank_bm25`` 的段落级 BM25 检索。

本模块只负责三件事：把 ``PaperParagraph`` 变成词项索引、按 BM25 打分、
把命中行号映射回原始段落。核心公式由 ``rank_bm25.BM25L`` 提供，这里不重复实现。
选择 BM25L 而不是 ``BM25Okapi`` 的原因：Okapi 的 IDF 在“两段语料、一个词只出现
在一段”这类极小语料上会退化为 0，导致精确命中也不得分；BM25L 的 IDF 始终为正，
更适合本项目按论文/段落做小规模过滤检索的场景。

分词策略面向英文论文段落：

* NFKC + 小写归一化；
* 常见英文虚词直接丢弃，保留 ``not`` / ``no`` 等否定词以外的普通功能词；
* 连字符、下划线和斜杠会同时产生原词、拆分词与合并词，
  例如 ``light-weight`` → ``light-weight`` / ``light`` / ``weight`` / ``lightweight``；
* ``e.g.`` / ``i.e.`` 这类点号缩写折叠成 ``eg`` / ``ie``；
* 小数与版本号（``94.2``、``v1.5``）保持完整；
* 不做词干化，也不把同义词映射到同一词项。

因此 BM25 擅长精确术语、缩写、数字和技术名称的匹配，但**不理解语义同义词**；
同义改写仍需要向量检索或混合检索。
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from researchpilot.errors import RetrievalError
from researchpilot.schemas import PaperParagraph

#: 词项：字母/数字开头，内部允许点、下划线、斜杠和连字符。
_TOKEN = re.compile(r"[a-z0-9]+(?:[._/\-][a-z0-9]+)*")

#: 点号缩写，例如 e.g. / i.e. / U.S.A.
_ABBREVIATION = re.compile(r"\b(?:[a-z]\.){2,}")
_APOSTROPHE = re.compile(r"(?<=[a-z])'(?=[a-z])")

#: 只移除高频功能词；方法名、指标、数据集等实词不进入此表。
STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "after",
        "again",
        "against",
        "al",
        "all",
        "also",
        "am",
        "an",
        "and",
        "any",
        "are",
        "arent",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "cant",
        "could",
        "couldnt",
        "did",
        "didnt",
        "do",
        "does",
        "doesnt",
        "doing",
        "dont",
        "down",
        "during",
        "each",
        "eg",
        "et",
        "few",
        "for",
        "from",
        "further",
        "had",
        "hadnt",
        "has",
        "hasnt",
        "have",
        "havent",
        "having",
        "he",
        "her",
        "here",
        "hers",
        "herself",
        "him",
        "himself",
        "his",
        "how",
        "i",
        "ie",
        "if",
        "in",
        "into",
        "is",
        "isnt",
        "it",
        "its",
        "itself",
        "just",
        "may",
        "me",
        "might",
        "more",
        "most",
        "my",
        "myself",
        "no",
        "nor",
        "not",
        "of",
        "off",
        "on",
        "once",
        "only",
        "or",
        "other",
        "our",
        "ours",
        "ourselves",
        "out",
        "over",
        "own",
        "per",
        "same",
        "she",
        "should",
        "shouldnt",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "themselves",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "until",
        "up",
        "very",
        "was",
        "wasnt",
        "we",
        "were",
        "werent",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "whose",
        "why",
        "will",
        "with",
        "within",
        "without",
        "wont",
        "would",
        "wouldnt",
        "you",
        "your",
        "yours",
        "yourself",
        "yourselves",
    }
)


def tokenize_bm25(text: str) -> list[str]:
    """把一段英文科技文本切成 BM25 词项。

    返回的是保留重复项的列表：BM25 需要词频信息，不能用集合去重。
    """
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    normalized = normalized.replace("’", "'").replace("‘", "'")
    normalized = _APOSTROPHE.sub("", normalized)
    normalized = _ABBREVIATION.sub(lambda match: match.group(0).replace(".", ""), normalized)

    tokens: list[str] = []
    for raw in _TOKEN.findall(normalized):
        raw = raw.strip("._/-")
        if not raw:
            continue
        variants = [raw]
        if any(separator in raw for separator in "-_/"):
            parts = [part for part in re.split(r"[-_/]", raw) if part]
            variants.extend(parts)
            if "-" in raw or "_" in raw:
                variants.append(re.sub(r"[-_]", "", raw))
        for token in variants:
            token = token.strip("._/-")
            if token and token not in STOPWORDS:
                tokens.append(token)
    return tokens


@dataclass(frozen=True, slots=True)
class BM25Hit:
    """一次 BM25 命中。"""

    paragraph: PaperParagraph
    score: float
    rank: int


class BM25Index:
    """跨论文段落的 BM25 倒排索引。"""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], Sequence[str]] = tokenize_bm25,
    ) -> None:
        if k1 < 0:
            raise ValueError("k1 不能为负数")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b 必须在 0 到 1 之间")
        self.k1 = float(k1)
        self.b = float(b)
        self._tokenizer = tokenizer
        self._paragraphs: list[PaperParagraph] = []
        self._keys: list[tuple[str, str]] = []
        self._tokenized: list[list[str]] = []
        self._bm25: Any = None

    @property
    def count(self) -> int:
        return len(self._paragraphs)

    @property
    def paragraphs(self) -> list[PaperParagraph]:
        return list(self._paragraphs)

    def sync(self, paragraphs: Sequence[PaperParagraph]) -> int:
        """用当前语料重建索引。

        同一 ``(paper_id, paragraph_id)`` 只保留一条；重复输入时**后出现的对象**
        覆盖正文，但保留首次出现的位置，便于稳定复现。
        """
        incoming: dict[tuple[str, str], PaperParagraph] = {}
        for paragraph in paragraphs:
            incoming[(paragraph.paper_id, paragraph.paragraph_id)] = paragraph

        self._paragraphs = list(incoming.values())
        self._keys = [(item.paper_id, item.paragraph_id) for item in self._paragraphs]
        self._tokenized = [list(self._tokenizer(item.text)) for item in self._paragraphs]

        if not self._paragraphs or not any(self._tokenized):
            self._bm25 = None
            return len(self._paragraphs)

        try:
            from rank_bm25 import BM25L
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出明确指引
            raise RetrievalError("未安装 rank-bm25，无法使用 BM25 检索；请安装项目依赖。") from exc

        try:
            self._bm25 = BM25L(self._tokenized, k1=self.k1, b=self.b)
        except Exception as exc:
            raise RetrievalError(f"BM25 索引构建失败：{type(exc).__name__}: {exc}") from exc
        return len(self._paragraphs)

    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        paper_ids: Sequence[str] | None = None,
        sections: Sequence[str] | None = None,
    ) -> list[BM25Hit]:
        """按 BM25 分数检索段落；空查询、空索引或无匹配时返回空列表。"""
        if top_k <= 0:
            return []
        query_terms = list(self._tokenizer(query or ""))
        if not query_terms or self._bm25 is None:
            return []

        try:
            scores = self._bm25.get_scores(query_terms)
        except Exception as exc:
            raise RetrievalError(f"BM25 查询失败：{type(exc).__name__}: {exc}") from exc

        allowed_papers = set(paper_ids) if paper_ids else None
        allowed_sections = set(sections) if sections else None
        ranked: list[tuple[float, tuple[str, str], PaperParagraph]] = []
        for key, paragraph, score in zip(self._keys, self._paragraphs, scores, strict=True):
            value = float(score)
            if value <= 0.0:
                continue
            if allowed_papers is not None and paragraph.paper_id not in allowed_papers:
                continue
            if allowed_sections is not None and paragraph.section not in allowed_sections:
                continue
            ranked.append((value, key, paragraph))

        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [
            BM25Hit(paragraph=paragraph, score=score, rank=rank)
            for rank, (score, _, paragraph) in enumerate(ranked[:top_k], start=1)
        ]


__all__ = ["STOPWORDS", "BM25Hit", "BM25Index", "tokenize_bm25"]
