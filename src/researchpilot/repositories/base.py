"""论文数据源的公共契约。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from researchpilot.schemas import Paper

#: ``ok`` 有结果；``empty`` 调用成功但没有匹配；``partial`` 有结果但部分条目解析失败。
SearchStatus = Literal["ok", "empty", "partial"]


@dataclass(slots=True)
class SearchOutcome:
    """一次检索的完整结果，用于区分"没结果"与"检索异常"。

    网络/服务失败**不**用 ``status`` 表示，而是抛
    :class:`researchpilot.errors.PaperSourceUnavailableError`，
    避免调用方把失败误读成"该领域没有论文"。
    """

    papers: list[Paper] = field(default_factory=list)
    status: SearchStatus = "ok"
    source: str = "unknown"
    queries: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    considered: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "source": self.source,
            "queries": list(self.queries),
            "errors": list(self.errors),
            "considered": self.considered,
            "returned": len(self.papers),
        }


class PaperRepository(Protocol):
    """论文数据源契约。"""

    source: str

    def search(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> list[Paper]:
        """按多个查询检索，返回去重并按相关度排序的论文。"""

    def search_detailed(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> SearchOutcome:
        """返回带状态与错误明细的检索结果。"""

    def get(self, paper_id: str) -> Paper | None:
        """按 ID 取单篇论文。"""


class BasePaperRepository:
    """为具体实现提供 ``search`` 的默认转发。"""

    source: str = "base"

    def search_detailed(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> SearchOutcome:
        raise NotImplementedError

    def search(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> list[Paper]:
        return self.search_detailed(
            queries, year_from=year_from, year_to=year_to, limit=limit
        ).papers
