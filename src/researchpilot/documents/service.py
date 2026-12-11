"""全文服务：下载 → 解析 → 段落检索。

对上层暴露的是"每篇论文的全文状态 + 可按查询挑选段落"，
下载与解析的失败都转成 ``FullTextDocument.status``，不会中断研究工作流。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from researchpilot.bm25 import BM25Index
from researchpilot.documents.evidence import build_evidence_ref
from researchpilot.documents.fetcher import PdfFetcher, PdfFetchError
from researchpilot.documents.parser import parse_pdf
from researchpilot.fusion import DEFAULT_RRF_K
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.runtime import WorkflowDeadlineError, check_active_run
from researchpilot.schemas import EvidenceRef, FullTextDocument, Paper, PaperParagraph
from researchpilot.snapshots import CorpusSnapshot

if TYPE_CHECKING:
    from researchpilot.vector_index import ParagraphIndex


class FullTextService:
    """获取全文并从一次研究任务的文档快照准备检索。"""

    def __init__(
        self,
        fetcher: PdfFetcher,
        *,
        parser: Callable[..., FullTextDocument] = parse_pdf,
        max_papers: int = 5,
        index: ParagraphIndex | None = None,
        bm25_index: BM25Index | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = 20,
    ) -> None:
        self._fetcher = fetcher
        self._parser = parser
        self._max_papers = max(1, max_papers)
        self._documents: dict[str, FullTextDocument] = {}
        self._retriever = ParagraphRetriever(
            index=index, bm25_index=bm25_index, rrf_k=rrf_k, candidate_k=candidate_k
        )

    def close(self) -> None:
        self._fetcher.close()

    # ------------------------------------------------------------------
    # 获取与解析
    # ------------------------------------------------------------------
    def prepare(
        self, papers: Sequence[Paper], *, force: bool = False
    ) -> dict[str, FullTextDocument]:
        """为一组论文准备全文；任何单篇失败都不影响其他论文。"""
        documents: dict[str, FullTextDocument] = {}
        for index, paper in enumerate(papers):
            check_active_run()
            documents[paper.paper_id] = self._prepare_one(paper, index=index, force=force)
        check_active_run()
        snapshot = CorpusSnapshot.from_documents(documents.values())
        self._retriever.prepare(snapshot, force=force)
        self._documents = documents
        return dict(documents)

    @property
    def snapshot(self) -> CorpusSnapshot | None:
        return self._retriever.snapshot

    @property
    def index(self) -> ParagraphIndex | None:
        return self._retriever.index

    @property
    def bm25_index(self) -> BM25Index:
        return self._retriever.bm25_index

    @property
    def indexed_paragraphs(self) -> int:
        return self._retriever.indexed_paragraphs

    @property
    def bm25_indexed_paragraphs(self) -> int:
        return self._retriever.bm25_indexed_paragraphs

    @property
    def index_errors(self) -> dict[str, str]:
        """本次 prepare 中失败的索引通道；正常时为空。"""
        return self._retriever.index_errors

    def _prepare_one(self, paper: Paper, *, index: int, force: bool) -> FullTextDocument:
        base: dict[str, Any] = {
            "paper_id": paper.paper_id,
            "title": paper.title,
            "source_url": paper.source_url,
            "pdf_url": paper.pdf_url,
        }
        if index >= self._max_papers:
            return FullTextDocument(
                **base,
                status="not_requested",
                message=f"超出本次全文处理上限（{self._max_papers} 篇）",
            )
        if not paper.pdf_url:
            return FullTextDocument(
                **base, status="not_available", message="该论文没有可用的 PDF 链接"
            )

        try:
            fetched = self._fetcher.fetch(paper, force=force)
        except PdfFetchError as exc:
            return FullTextDocument(
                **base,
                status="download_failed",
                message=f"{exc.category}: {exc}",
            )

        check_active_run()
        try:
            document = self._parser(
                fetched.path,
                paper_id=paper.paper_id,
                title=paper.title,
                source_url=paper.source_url,
                pdf_url=paper.pdf_url,
                from_cache=fetched.from_cache,
                byte_size=fetched.byte_size,
            )
        except WorkflowDeadlineError:
            raise
        except Exception as exc:
            document = FullTextDocument(
                **base,
                local_path=str(fetched.path),
                status="parse_failed",
                message=f"{type(exc).__name__}: {exc}",
            )

        if document.status == "parse_failed":
            # 缓存里的文件可能已损坏，清掉以便下次重新下载。
            self._fetcher.invalidate(paper.paper_id)
        return document

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def document(self, paper_id: str) -> FullTextDocument | None:
        return self._documents.get(paper_id)

    def paragraphs(self, paper_id: str) -> list[PaperParagraph]:
        snapshot = self.snapshot
        if snapshot is not None:
            for document in snapshot.documents:
                if document.paper_id == paper_id:
                    return list(document.paragraphs)
        return []

    def paragraph(self, paper_id: str, paragraph_id: str) -> PaperParagraph | None:
        for paragraph in self.paragraphs(paper_id):
            if paragraph.paragraph_id == paragraph_id:
                return paragraph
        return None

    def search(self, paper_id: str, query: str, *, limit: int = 4) -> list[PaperParagraph]:
        """对一篇论文运行共享的关键词排序。"""
        return self.search_paragraphs(paper_id, query, limit=limit, mode="keyword")

    def evidence_for(self, paper_id: str, query: str, *, limit: int = 3) -> list[EvidenceRef]:
        document = self._documents.get(paper_id)
        if document is None or not document.usable:
            return []
        return [
            build_evidence_ref(document, paragraph)
            for paragraph in self.search(paper_id, query, limit=limit)
        ]

    def analysis_context(
        self,
        paper_id: str,
        query: str,
        *,
        limit: int = 10,
        mode: str = "keyword",
    ) -> list[PaperParagraph]:
        """挑选用于论文分析的全文证据。

        先取共享排序的命中段落，预算有余量时再补主要章节的代表段落。
        按正文顺序向 Agent 提供上下文，保留快照中的页码与段落 ID。
        """
        if limit <= 0:
            return []
        paragraphs = self.paragraphs(paper_id)
        if not paragraphs:
            return []

        selected: list[PaperParagraph] = []
        seen: set[str] = set()

        def add(paragraph: PaperParagraph) -> None:
            if paragraph.paragraph_id not in seen and len(selected) < limit:
                selected.append(paragraph)
                seen.add(paragraph.paragraph_id)

        for paragraph in self.search_paragraphs(paper_id, query, limit=limit, mode=mode):
            add(paragraph)
            if len(selected) >= limit:
                break

        section_order = (
            "abstract",
            "introduction",
            "related_work",
            "method",
            "experiments",
            "results",
            "discussion",
            "conclusion",
        )
        for section in section_order:
            if len(selected) >= limit:
                break
            for paragraph in paragraphs:
                if paragraph.section == section:
                    add(paragraph)
                    break

        if len(selected) < limit:
            for paragraph in paragraphs:
                if paragraph.section != "references":
                    add(paragraph)
                if len(selected) >= limit:
                    break

        selected.sort(key=lambda paragraph: (paragraph.page_start, paragraph.paragraph_id))
        return selected

    # ------------------------------------------------------------------
    # 语义检索
    # ------------------------------------------------------------------
    def semantic_search(
        self,
        query: str,
        *,
        top_k: int = 8,
        paper_ids: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[PaperParagraph]:
        """跨论文向量检索；索引未初始化或不可用时显式报错。"""
        return self._retriever.search(
            query, mode="vector", top_k=top_k, paper_ids=paper_ids, sections=sections
        )

    def bm25_search(
        self,
        query: str,
        *,
        top_k: int = 8,
        paper_ids: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[PaperParagraph]:
        """跨论文 BM25 检索；空查询/空索引返回空列表。"""
        return self._retriever.search(
            query, mode="bm25", top_k=top_k, paper_ids=paper_ids, sections=sections
        )

    def hybrid_search(
        self,
        query: str,
        *,
        top_k: int = 8,
        paper_ids: list[str] | None = None,
        sections: list[str] | None = None,
        candidate_k: int | None = None,
    ) -> list[PaperParagraph]:
        """跨论文运行 BM25、向量召回和 RRF 融合。"""
        return self._retriever.search(
            query,
            mode="hybrid",
            top_k=top_k,
            paper_ids=paper_ids,
            sections=sections,
            candidate_k=candidate_k,
        )

    def search_paragraphs(
        self,
        paper_id: str,
        query: str,
        *,
        limit: int = 4,
        mode: str = "keyword",
    ) -> list[PaperParagraph]:
        """按配置选择检索策略，返回同一套 ``PaperParagraph``。"""
        return self._retriever.search(query, mode=mode, top_k=limit, paper_ids=[paper_id])

    # ------------------------------------------------------------------
    # 报告
    # ------------------------------------------------------------------
    def summary(self) -> dict[str, dict[str, Any]]:
        return {
            paper_id: {
                "status": document.status,
                "page_count": document.page_count,
                "paragraph_count": len(document.paragraphs),
                "from_cache": document.from_cache,
                "parser": document.parser,
                "parser_version": document.parser_version,
                "message": document.message,
                "local_path": document.local_path,
            }
            for paper_id, document in self._documents.items()
        }

    def stats(self) -> dict[str, int]:
        documents = list(self._documents.values())
        return {
            "requested": len(documents),
            "parsed": sum(1 for doc in documents if doc.status == "parsed"),
            "empty_text": sum(1 for doc in documents if doc.status == "empty_text"),
            "download_failed": sum(1 for doc in documents if doc.status == "download_failed"),
            "parse_failed": sum(1 for doc in documents if doc.status == "parse_failed"),
            "not_available": sum(1 for doc in documents if doc.status == "not_available"),
            "pages": sum(doc.page_count for doc in documents),
        }

    @staticmethod
    def cache_dir_of(fetcher: PdfFetcher) -> Path:
        return fetcher.cache_dir
