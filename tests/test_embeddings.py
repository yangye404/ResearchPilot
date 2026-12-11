"""Embedding 后端的离线测试（不下载模型）。"""

from __future__ import annotations

import numpy as np
import pytest

from researchpilot.embeddings import BGEEmbedding, HashingEmbedding


def test_hashing_embedding_shape_and_dimension():
    backend = HashingEmbedding(dimension=32)
    vectors = backend.encode_documents(["smoke detection", "wildfire dataset"])
    assert vectors.shape == (2, 32)
    assert vectors.dtype == np.float32


def test_hashing_embedding_is_l2_normalized():
    backend = HashingEmbedding(dimension=16)
    vectors = backend.encode_documents(["smoke detection network"])
    assert np.isclose(np.linalg.norm(vectors[0]), 1.0)


def test_query_and_document_use_same_space():
    backend = HashingEmbedding(dimension=32)
    query = backend.encode_query("smoke detection")
    document = backend.encode_documents(["smoke detection"])[0]
    assert query.shape == document.shape
    assert float(np.dot(query, document)) > 0.99


def test_empty_document_batch_returns_empty_matrix():
    backend = HashingEmbedding(dimension=16)
    vectors = backend.encode_documents([])
    assert vectors.shape == (0, 16)


def test_empty_text_does_not_crash():
    backend = HashingEmbedding(dimension=16)
    vectors = backend.encode_documents(["", "real text"])
    assert vectors.shape == (2, 16)


def test_dimension_must_be_sane():
    with pytest.raises(ValueError):
        HashingEmbedding(dimension=2)


def test_bge_backend_is_lazy_and_does_not_load_at_construction():
    """构造 BGE 后端不应触发模型加载或网络访问。"""
    backend = BGEEmbedding(model_name="BAAI/bge-small-en-v1.5", device="cpu")
    assert backend._model is None
    assert backend.name == "BAAI/bge-small-en-v1.5"
