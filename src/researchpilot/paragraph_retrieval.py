"""Rank paragraph candidates from the same versioned corpus in research and evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from time import perf_counter
from typing import TYPE_CHECKING

from researchpilot.bm25 import BM25Index
from researchpilot.errors import HybridRetrievalError, RetrievalError
from researchpilot.evaluation_setup_retrieval import (
    EvaluationSetupEvidence,
    find_evaluation_setup,
    include_evaluation_setup,
)
from researchpilot.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from researchpilot.method_overview_retrieval import find_method_overviews, include_method_overviews
from researchpilot.model_input_retrieval import find_input_descriptions, include_model_inputs
from researchpilot.reproduction_setup_retrieval import (
    find_reproduction_settings,
    include_reproduction_settings,
)
from researchpilot.result_table_retrieval import (
    ResultTable,
    find_result_tables,
    include_result_tables,
)
from researchpilot.retrieval import tokenize
from researchpilot.runtime import WorkflowDeadlineError, check_active_run
from researchpilot.schemas import PaperParagraph

if TYPE_CHECKING:
    from researchpilot.snapshots import CorpusSnapshot
    from researchpilot.vector_index import ParagraphIndex


def keyword_rank(
    paragraphs: Sequence[PaperParagraph],
    query: str,
    *,
    top_k: int,
    paper_ids: list[str] | None = None,
    sections: list[str] | None = None,
) -> list[PaperParagraph]:
    """Rank by token overlap, breaking ties by paper ID and paragraph ID."""
    terms = tokenize(query or "")
    if not terms or top_k <= 0:
        return []
    allowed_papers = set(paper_ids or ())
    allowed_sections = set(sections or ())
    scored: list[tuple[int, str, str, PaperParagraph]] = []
    for paragraph in paragraphs:
        if allowed_papers and paragraph.paper_id not in allowed_papers:
            continue
        if allowed_sections and paragraph.section not in allowed_sections:
            continue
        overlap = len(terms & tokenize(paragraph.text))
        if overlap:
            scored.append((-overlap, paragraph.paper_id, paragraph.paragraph_id, paragraph))
    scored.sort(key=lambda item: item[:3])
    return [item[3] for item in scored[:top_k]]


class ParagraphRetriever:
    """Prepare retrieval routes for a corpus snapshot and apply shared ranking settings."""

    def __init__(
        self,
        *,
        index: ParagraphIndex | None = None,
        bm25_index: BM25Index | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = 20,
    ) -> None:
        if rrf_k < 0:
            raise ValueError("RRF 常数 k 不能为负数")
        self.index = index
        self.bm25_index = bm25_index if bm25_index is not None else BM25Index()
        self.snapshot: CorpusSnapshot | None = None
        self._result_tables: tuple[ResultTable, ...] = ()
        self._method_overviews: tuple[PaperParagraph, ...] = ()
        self._input_descriptions: tuple[PaperParagraph, ...] = ()
        self._reproduction_settings: tuple[PaperParagraph, ...] = ()
        self._evaluation_setup = EvaluationSetupEvidence()
        self._rrf_k = rrf_k
        self._candidate_k = max(1, candidate_k)
        self._index_errors: dict[str, str] = {}
        self.index_build_ms: dict[str, float] = {"bm25": 0.0, "vector": 0.0}
        self.indexed_paragraphs = 0
        self.bm25_indexed_paragraphs = 0

    @property
    def index_errors(self) -> dict[str, str]:
        return dict(self._index_errors)

    def prepare(self, snapshot: CorpusSnapshot, *, force: bool = False) -> None:
        """Build or restore both indexes against this snapshot only."""
        check_active_run()
        self.snapshot = None
        self._result_tables = ()
        self._method_overviews = ()
        self._input_descriptions = ()
        self._reproduction_settings = ()
        self._evaluation_setup = EvaluationSetupEvidence()
        self._index_errors.clear()
        self.indexed_paragraphs = 0
        self.bm25_indexed_paragraphs = 0
        self.index_build_ms = {"bm25": 0.0, "vector": 0.0}
        started = perf_counter()
        try:
            self.bm25_indexed_paragraphs = self.bm25_index.sync(snapshot.paragraphs)
        except WorkflowDeadlineError:
            raise
        except Exception as exc:
            self._index_errors["bm25"] = f"{type(exc).__name__}: {exc}"
        self.index_build_ms["bm25"] = round((perf_counter() - started) * 1000, 3)

        if self.index is not None:
            check_active_run()
            started = perf_counter()
            try:
                self.indexed_paragraphs = self.index.sync_snapshot(snapshot, force=force)
            except WorkflowDeadlineError:
                raise
            except Exception as exc:
                self._index_errors["vector"] = f"{type(exc).__name__}: {exc}"
            self.index_build_ms["vector"] = round((perf_counter() - started) * 1000, 3)
        check_active_run()
        self._result_tables = find_result_tables(snapshot.paragraphs)
        self._method_overviews = find_method_overviews(snapshot.paragraphs)
        self._input_descriptions = find_input_descriptions(snapshot.paragraphs)
        self._reproduction_settings = find_reproduction_settings(snapshot.paragraphs)
        self._evaluation_setup = find_evaluation_setup(snapshot.paragraphs, self._result_tables)
        self.snapshot = snapshot

    def _search_index(
        self,
        mode: str,
        query: str,
        *,
        top_k: int,
        paper_ids: list[str] | None,
        sections: list[str] | None,
    ) -> list[PaperParagraph]:
        label = "BM25" if mode == "bm25" else "向量"
        if mode in self._index_errors:
            raise RetrievalError(f"{label}索引不可用：{self._index_errors[mode]}")
        index = self.bm25_index if mode == "bm25" else self.index
        if index is None:
            raise RetrievalError("向量检索未初始化：请提供 ParagraphIndex")
        if self.snapshot is None:
            return []
        return [
            hit.paragraph
            for hit in index.search(query, top_k=top_k, paper_ids=paper_ids, sections=sections)
        ]

    def search(
        self,
        query: str,
        *,
        mode: str = "keyword",
        top_k: int = 8,
        paper_ids: list[str] | None = None,
        sections: list[str] | None = None,
        candidate_k: int | None = None,
    ) -> list[PaperParagraph]:
        """Return ranked paragraphs before any prompt context selection."""
        check_active_run()
        ranking = self._rank(
            query,
            mode=mode,
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
            candidate_k=candidate_k,
        )
        ranking = include_method_overviews(
            query,
            ranking,
            self._method_overviews,
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
        )
        ranking = include_result_tables(
            query, ranking, self._result_tables, top_k=top_k, paper_ids=paper_ids, sections=sections
        )
        ranking = include_evaluation_setup(
            query,
            ranking,
            self._evaluation_setup,
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
        )
        ranking = include_model_inputs(
            query,
            ranking,
            self._input_descriptions,
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
        )
        return include_reproduction_settings(
            query or "",
            ranking,
            self._reproduction_settings,
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
        )

    def _rank(
        self,
        query: str,
        *,
        mode: str,
        top_k: int,
        paper_ids: list[str] | None,
        sections: list[str] | None,
        candidate_k: int | None,
    ) -> list[PaperParagraph]:
        normalized = (mode or "").strip().lower()
        if normalized == "keyword":
            return keyword_rank(
                self.snapshot.paragraphs if self.snapshot is not None else (),
                query,
                top_k=top_k,
                paper_ids=paper_ids,
                sections=sections,
            )
        if normalized in {"bm25", "vector"}:
            return self._search_index(
                normalized, query, top_k=top_k, paper_ids=paper_ids, sections=sections
            )
        if normalized == "hybrid":
            pool = max(top_k, candidate_k or self._candidate_k)
            rankings = {}
            for channel in ("bm25", "vector"):
                check_active_run()
                try:
                    rankings[channel] = self._search_index(
                        channel, query, top_k=pool, paper_ids=paper_ids, sections=sections
                    )
                except WorkflowDeadlineError:
                    raise
                except Exception as exc:
                    raise HybridRetrievalError(f"{channel} 检索失败：{exc}") from exc
            return [
                hit.paragraph
                for hit in reciprocal_rank_fusion(rankings, k=self._rrf_k, top_k=top_k)
            ]
        raise RetrievalError(f"未知检索模式 {mode!r}；可选 keyword/vector/bm25/hybrid")
