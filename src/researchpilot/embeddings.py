"""文本向量化后端。

默认后端是 Sentence-Transformers 加载的 **BGE** 模型；``sentence_transformers``
与 ``torch`` 都在首次使用时才导入，避免关键词检索模式承担加载开销。

测试使用 :class:`HashingEmbedding`：确定性、无网络、无需模型文件。
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from researchpilot.errors import ResearchPilotError
from researchpilot.retrieval import tokenize

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
#: BGE v1.5 英文检索模型建议的查询前缀。
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
PLACEHOLDER_TEXT = "[empty]"


class EmbeddingError(ResearchPilotError):
    """向量化失败（模型缺失、设备不可用、输出异常）。"""


class EmbeddingBackend(Protocol):
    """向量后端契约：文档与查询分别编码。"""

    name: str
    dimension: int

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        """返回 ``(n, dimension)`` 的 L2 归一化 float32 矩阵。"""

    def encode_query(self, text: str) -> np.ndarray:
        """返回 ``(dimension,)`` 的 L2 归一化 float32 向量。"""


def _normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class BGEEmbedding:
    """Sentence-Transformers 封装的 BGE 向量后端（CPU/GPU 均可）。"""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
        cache_dir: str | None = None,
        query_prefix: str = QUERY_PREFIX,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, batch_size)
        self.cache_dir = cache_dir
        self.query_prefix = query_prefix
        self._model = None
        self._dimension: int | None = None

    @property
    def name(self) -> str:
        return self.model_name

    @property
    def dimension(self) -> int:
        self._load()
        assert self._dimension is not None
        return self._dimension

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - 依赖缺失时给出指引
            raise EmbeddingError("未安装 sentence-transformers / torch，无法使用向量检索") from exc

        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise EmbeddingError(f"设备 {self.device!r} 不可用：当前环境没有可用的 CUDA")
        try:
            model = SentenceTransformer(
                self.model_name, device=self.device, cache_folder=self.cache_dir
            )
        except Exception as exc:
            raise EmbeddingError(
                f"加载嵌入模型失败：{self.model_name}。"
                "首次使用需要联网下载模型，或把 RESEARCHPILOT_EMBEDDING_MODEL "
                f"指向本地模型目录。原始错误：{type(exc).__name__}: {exc}"
            ) from exc
        self._model = model
        getter = getattr(model, "get_embedding_dimension", None)
        if getter is None:  # 旧版 sentence-transformers
            getter = model.get_sentence_embedding_dimension
        self._dimension = int(getter())
        return model

    def encode_documents(
        self, texts: Sequence[str], *, batch_size: int | None = None
    ) -> np.ndarray:
        return self._encode(texts, batch_size=batch_size)

    def encode_query(self, text: str) -> np.ndarray:
        vectors = self._encode([self.query_prefix + (text or "")])
        return vectors[0]

    def _encode(self, texts: Sequence[str], *, batch_size: int | None = None) -> np.ndarray:
        items = [PLACEHOLDER_TEXT if not (text or "").strip() else text for text in texts]
        if not items:
            return np.zeros((0, self.dimension), dtype=np.float32)
        model = self._load()
        try:
            vectors = model.encode(
                items,
                batch_size=batch_size or self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"生成向量失败：{type(exc).__name__}: {exc}") from exc
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(items):
            raise EmbeddingError(f"嵌入输出形状异常：{matrix.shape}")
        return _normalize(matrix)


class HashingEmbedding:
    """确定性测试替身：按词项哈希到固定维度，再做 L2 归一化。

    只用于验证索引与检索管线，**不代表语义模型效果**。
    """

    def __init__(self, dimension: int = 64) -> None:
        if dimension < 8:
            raise ValueError("dimension 过小")
        self._dimension = dimension

    @property
    def name(self) -> str:
        return f"hashing-{self._dimension}"

    @property
    def dimension(self) -> int:
        return self._dimension

    def encode_documents(self, texts: Sequence[str], *, batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return np.vstack([self._vector(text) for text in texts])

    def encode_query(self, text: str) -> np.ndarray:
        return self._vector(text)[0]

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros((1, self._dimension), dtype=np.float32)
        for term in tokenize(text):
            digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest, "big") % self._dimension
            vector[0, index] += 1.0
        return _normalize(vector)
