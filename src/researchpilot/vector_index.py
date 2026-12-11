"""FAISS 段落向量索引。

产品检索以语料快照为段落元数据的来源，向量按快照和嵌入后端存入单一文件，
校验后用这些向量重建进程内的 FAISS 索引。独立的 ``save`` / ``load`` 仍支持
原有的 ``index.faiss``、``vectors.npy`` 与 ``manifest.json`` 格式。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING, Any
from zipfile import BadZipFile

import numpy as np

from researchpilot.embeddings import EmbeddingBackend
from researchpilot.errors import ResearchPilotError
from researchpilot.runtime import check_active_run
from researchpilot.schemas import PaperParagraph

if TYPE_CHECKING:
    from researchpilot.snapshots import CorpusSnapshot

INDEX_VERSION = 1
INDEX_FILE = "index.faiss"
VECTORS_FILE = "vectors.npy"
MANIFEST_FILE = "manifest.json"
_SNAPSHOT_DIRECTORY = "snapshots"
_SNAPSHOT_CACHE_VERSION = 1
logger = logging.getLogger(__name__)


class VectorIndexError(ResearchPilotError):
    """索引构建或加载失败。"""


class IndexMismatchError(VectorIndexError):
    """持久化索引与当前模型/维度/版本不匹配。"""


@dataclass(slots=True)
class ParagraphHit:
    """一次语义检索命中。"""

    paragraph: PaperParagraph
    score: float
    rank: int


@dataclass(slots=True)
class _Record:
    paragraph: PaperParagraph
    text_hash: str


def _faiss():
    import faiss

    return faiss


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


class ParagraphIndex:
    """跨论文的段落向量索引。"""

    def __init__(
        self,
        embedding: EmbeddingBackend,
        *,
        storage_dir: str | Path | None = None,
        index_version: int = INDEX_VERSION,
    ) -> None:
        self.embedding = embedding
        self.storage_dir = Path(storage_dir) if storage_dir else None
        self.index_version = index_version
        self._records: dict[tuple[str, str], tuple[_Record, np.ndarray]] = {}
        self._order: list[tuple[str, str]] = []
        self._index: Any = None
        self._snapshot_id: str | None = None
        self.embedded_count = 0
        self.reused_count = 0

    # ------------------------------------------------------------------
    # 属性
    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        return len(self._records)

    @property
    def dimension(self) -> int:
        return int(self.embedding.dimension)

    @property
    def model_name(self) -> str:
        return str(self.embedding.name)

    # ------------------------------------------------------------------
    # 构建
    # ------------------------------------------------------------------
    def sync(self, paragraphs: list[PaperParagraph]) -> int:
        """用当前语料重建索引，复用未变化段落的向量。

        返回本次新向量化的段落数量。输入之外的旧段落会被删除，
        因此重新解析或删除论文都不会留下过期条目。
        """
        count = self._sync(paragraphs, reuse=True)
        self._snapshot_id = None
        return count

    def _sync(self, paragraphs: list[PaperParagraph], *, reuse: bool) -> int:
        incoming = {(p.paper_id, p.paragraph_id): p for p in paragraphs}
        rebuilt: dict[tuple[str, str], tuple[_Record, np.ndarray]] = {}
        pending: list[tuple[tuple[str, str], _Record]] = []
        for key, paragraph in incoming.items():
            record = _Record(paragraph=paragraph, text_hash=_hash_text(paragraph.text))
            cached = self._records.get(key) if reuse else None
            if cached is not None and cached[0].paragraph.text == paragraph.text:
                rebuilt[key] = (record, cached[1])
            else:
                pending.append((key, record))

        if pending:
            vectors = self.embedding.encode_documents(
                [record.paragraph.text for _, record in pending]
            )
            vectors = self._validate_vectors(vectors, expected=len(pending))
            for (key, record), vector in zip(pending, vectors, strict=True):
                rebuilt[key] = (record, vector)

        check_active_run()
        self._replace_records(rebuilt)
        self.embedded_count = len(pending)
        self.reused_count += len(rebuilt) - len(pending)
        return len(pending)

    def _validate_vectors(self, vectors: np.ndarray, *, expected: int) -> np.ndarray:
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise VectorIndexError(f"向量维度异常：{matrix.shape}")
        if matrix.shape[0] != expected:
            raise VectorIndexError(f"向量数量不匹配：期望 {expected}，实际 {matrix.shape[0]}")
        if matrix.shape[1] != self.dimension:
            raise VectorIndexError(
                f"向量维度不匹配：模型输出 {matrix.shape[1]}，索引期望 {self.dimension}"
            )
        if not np.isfinite(matrix).all():
            raise VectorIndexError("向量包含 NaN/Inf")
        return matrix

    def _replace_records(self, records: dict[tuple[str, str], tuple[_Record, np.ndarray]]) -> None:
        keys = sorted(records)
        index = None
        if keys:
            faiss = _faiss()
            index = faiss.IndexFlatIP(self.dimension)
            matrix = np.vstack([records[key][1] for key in keys]).astype(np.float32)
            faiss.normalize_L2(matrix)
            index.add(matrix)
        self._records = records
        self._order = keys
        self._index = index

    @staticmethod
    def has_snapshot_cache(directory: str | Path) -> bool:
        return any(
            path.is_file() for path in (Path(directory) / _SNAPSHOT_DIRECTORY).glob("*/*.npz")
        )

    def sync_snapshot(self, snapshot: CorpusSnapshot, *, force: bool = False) -> int:
        """Load or rebuild the vectors for one snapshot; return newly encoded rows."""
        check_active_run()
        paragraphs = sorted(snapshot.paragraphs, key=lambda p: (p.paper_id, p.paragraph_id))
        if not paragraphs:
            return self.sync([])

        target = None
        header: dict[str, Any] = {}
        if self.storage_dir is not None:
            identity = {
                "version": _SNAPSHOT_CACHE_VERSION,
                "backend": f"{type(self.embedding).__module__}.{type(self.embedding).__qualname__}",
                "model": self.model_name,
                "dimension": self.dimension,
            }
            model_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
            target = (
                self.storage_dir / _SNAPSHOT_DIRECTORY / snapshot.snapshot_id / f"{model_key}.npz"
            )
            header = {**identity, "snapshot_id": snapshot.snapshot_id}
            matrix = None if force else self._read_snapshot_vectors(target, header, len(paragraphs))
            if matrix is not None:
                check_active_run()
                records = {
                    (p.paper_id, p.paragraph_id): (_Record(p, _hash_text(p.text)), vector)
                    for p, vector in zip(paragraphs, matrix, strict=True)
                }
                self._replace_records(records)
                self._snapshot_id = snapshot.snapshot_id
                self.embedded_count = 0
                self.reused_count += len(records)
                return 0

        # Reuse vectors from a previously verified snapshot, but never seed the
        # snapshot cache from a legacy index whose rows may not match its manifest.
        count = self._sync(paragraphs, reuse=self._snapshot_id is not None and not force)
        self._snapshot_id = snapshot.snapshot_id
        if target is not None:
            matrix = np.vstack([self._records[key][1] for key in self._order])
            try:
                self._publish_snapshot_vectors(target, header, matrix)
            except OSError as exc:
                logger.warning("无法保存快照向量缓存：%s", exc)
        return count

    def _read_snapshot_vectors(
        self, target: Path, header: dict[str, Any], count: int
    ) -> np.ndarray | None:
        try:
            with np.load(target, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].item())
                matrix = archive["vectors"]
            if matrix.dtype != np.float32:
                return None
            checksum = hashlib.sha256(matrix.tobytes()).hexdigest()
            if metadata != {**header, "vectors_sha256": checksum}:
                return None
            return self._validate_vectors(matrix, expected=count)
        except (OSError, EOFError, KeyError, TypeError, ValueError, BadZipFile, VectorIndexError):
            return None

    @staticmethod
    def _publish_snapshot_vectors(target: Path, header: dict[str, Any], matrix: np.ndarray) -> None:
        check_active_run()
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(matrix.tobytes()).hexdigest()
        partial = None
        try:
            with NamedTemporaryFile(dir=target.parent, suffix=".tmp", delete=False) as handle:
                partial = Path(handle.name)
                np.savez(
                    handle,
                    metadata=json.dumps({**header, "vectors_sha256": digest}),
                    vectors=matrix,
                )
            check_active_run()
            os.replace(partial, target)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # 检索
    # ------------------------------------------------------------------
    def search(
        self,
        query: str,
        *,
        top_k: int = 8,
        paper_ids: list[str] | None = None,
        sections: list[str] | None = None,
    ) -> list[ParagraphHit]:
        text = (query or "").strip()
        if not text or top_k <= 0:
            return []
        if self._index is None or self.count == 0:
            return []

        vector = np.asarray(self.embedding.encode_query(text), dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != self.dimension:
            raise VectorIndexError(f"查询向量维度不匹配：{vector.shape} vs {self.dimension}")
        query_matrix = vector.reshape(1, -1)
        _faiss().normalize_L2(query_matrix)

        allowed_papers = set(paper_ids) if paper_ids else None
        allowed_sections = set(sections) if sections else None
        # 先全量召回再过滤可避免漏掉目标论文/章节。查询无过滤条件时多取一条，
        # 只有分数相同的条目跨越截断位置才扩大候选，以保持两种范围的并列顺序一致。
        filtered = allowed_papers is not None or allowed_sections is not None
        fetch = self.count if filtered else min(self.count, top_k + 1)
        scores, indices = self._index.search(query_matrix, fetch)
        if fetch < self.count and scores[0][-1] == scores[0][top_k - 1]:
            scores, indices = self._index.search(query_matrix, self.count)

        hits: list[ParagraphHit] = []
        ranked = sorted(zip(scores[0], indices[0], strict=True), key=lambda hit: (-hit[0], hit[1]))
        for score, row in ranked:
            if row < 0:
                continue
            paragraph = self._records[self._order[row]][0].paragraph
            if allowed_papers is not None and paragraph.paper_id not in allowed_papers:
                continue
            if allowed_sections is not None and paragraph.section not in allowed_sections:
                continue
            hits.append(ParagraphHit(paragraph=paragraph, score=float(score), rank=len(hits) + 1))
            if len(hits) >= top_k:
                break
        return hits

    # ------------------------------------------------------------------
    # 持久化
    # ------------------------------------------------------------------
    def save(self, directory: str | Path | None = None) -> Path:
        target = Path(directory) if directory else self.storage_dir
        if target is None:
            raise VectorIndexError("未配置索引存储目录")
        target.mkdir(parents=True, exist_ok=True)
        faiss = _faiss()

        keys = self._order
        if keys:
            matrix = np.vstack([self._records[key][1] for key in keys]).astype(np.float32)
        else:
            matrix = np.zeros((0, self.dimension), dtype=np.float32)

        index = faiss.IndexFlatIP(self.dimension)
        if len(matrix):
            faiss.normalize_L2(matrix)
            index.add(matrix)

        vectors_path = target / VECTORS_FILE
        index_path = target / INDEX_FILE
        manifest_path = target / MANIFEST_FILE
        vectors_tmp = target / f"{VECTORS_FILE}.tmp"
        index_tmp = target / f"{INDEX_FILE}.tmp"
        manifest_tmp = target / f"{MANIFEST_FILE}.tmp"
        with vectors_tmp.open("wb") as handle:
            np.save(handle, matrix)
        faiss.write_index(index, str(index_tmp))

        manifest = {
            "index_version": self.index_version,
            "model_name": self.model_name,
            "dimension": self.dimension,
            "count": len(keys),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "paragraphs": [
                {
                    "paper_id": self._records[key][0].paragraph.paper_id,
                    "paragraph_id": self._records[key][0].paragraph.paragraph_id,
                    "section": self._records[key][0].paragraph.section,
                    "page_start": self._records[key][0].paragraph.page_start,
                    "page_end": self._records[key][0].paragraph.page_end,
                    "text": self._records[key][0].paragraph.text,
                    "text_hash": self._records[key][0].text_hash,
                }
                for key in keys
            ],
        }
        manifest_tmp.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        os.replace(vectors_tmp, vectors_path)
        os.replace(index_tmp, index_path)
        # manifest 最后落盘：加载时以它为准校验另外两个文件。
        os.replace(manifest_tmp, manifest_path)
        return target

    @classmethod
    def load(cls, directory: str | Path, embedding: EmbeddingBackend) -> ParagraphIndex:
        target = Path(directory)
        manifest_path = target / MANIFEST_FILE
        if not manifest_path.exists():
            raise VectorIndexError(f"索引清单不存在：{manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        if int(manifest.get("index_version", -1)) != INDEX_VERSION:
            raise IndexMismatchError(
                f"索引版本不匹配：文件 {manifest.get('index_version')}，"
                f"当前 {INDEX_VERSION}；请重建索引"
            )
        if str(manifest.get("model_name")) != str(embedding.name):
            raise IndexMismatchError(
                f"索引模型不匹配：文件 {manifest.get('model_name')!r}，"
                f"当前 {embedding.name!r}；请重建索引"
            )
        dimension = int(manifest.get("dimension", -1))
        if dimension != int(embedding.dimension):
            raise IndexMismatchError(
                f"向量维度不匹配：文件 {dimension}，当前 {embedding.dimension}；请重建索引"
            )

        records: dict[tuple[str, str], tuple[_Record, np.ndarray]] = {}
        vectors_path = target / VECTORS_FILE
        index_path = target / INDEX_FILE
        if not vectors_path.exists() or not index_path.exists():
            raise VectorIndexError("索引文件不完整，请重建")

        matrix = np.load(vectors_path)
        index = _faiss().read_index(str(index_path))
        entries = manifest.get("paragraphs") or []
        declared = int(manifest.get("count", -1))
        if not (declared == len(entries) == matrix.shape[0] == index.ntotal):
            raise VectorIndexError("索引与段落元数据不一致（count 校验失败），请重建")
        if matrix.ndim != 2 or matrix.shape[1] != dimension:
            raise VectorIndexError("向量文件维度与清单不符，请重建")

        for row, entry in enumerate(entries):
            paragraph = PaperParagraph(
                paper_id=entry["paper_id"],
                paragraph_id=entry["paragraph_id"],
                section=entry.get("section") or "unknown",
                page_start=int(entry.get("page_start") or 1),
                page_end=int(entry.get("page_end") or 1),
                text=entry["text"],
            )
            key = (paragraph.paper_id, paragraph.paragraph_id)
            records[key] = (
                _Record(paragraph=paragraph, text_hash=str(entry.get("text_hash") or "")),
                np.asarray(matrix[row], dtype=np.float32),
            )

        instance = cls(embedding, storage_dir=target)
        instance._records = records
        instance._order = sorted(records)
        instance._index = index
        return instance
