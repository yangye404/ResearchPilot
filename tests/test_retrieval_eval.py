"""检索评估工具本身的测试（不评价任何真实模型）。"""

from __future__ import annotations

import json

from researchpilot.embeddings import HashingEmbedding
from researchpilot.evaluation import (
    EVAL_QUERIES,
    SYNTHETIC_CORPUS,
    main,
    render_markdown,
    run_evaluation,
)


def test_eval_corpus_is_explicitly_synthetic():
    assert len(SYNTHETIC_CORPUS) >= 6
    assert all(paragraph.paper_id.startswith("syn-") for paragraph in SYNTHETIC_CORPUS)


def test_eval_covers_required_query_kinds():
    kinds = {item.kind for item in EVAL_QUERIES}
    assert {"semantic_paraphrase", "term_match", "cross_paper"} <= kinds


def test_evaluation_runs_with_deterministic_backend():
    result = run_evaluation(HashingEmbedding(dimension=64), top_k=3)

    assert result["synthetic"] is True
    assert result["corpus_size"] == len(SYNTHETIC_CORPUS)
    assert result["retrieval_snapshot"]["paragraph_count"] == result["corpus_size"]
    assert len(result["queries"]) == len(EVAL_QUERIES)
    assert result["candidate_k"] >= result["top_k"]
    assert result["rrf_k"] == 60
    assert 0.0 <= result["keyword_hit_at_k"] <= 1.0
    assert 0.0 <= result["vector_hit_at_k"] <= 1.0
    assert 0.0 <= result["bm25_hit_at_k"] <= 1.0
    assert 0.0 <= result["hybrid_hit_at_k"] <= 1.0
    for row in result["queries"]:
        assert row["keyword_rank"] is None or row["keyword_rank"] >= 1
        assert row["vector_rank"] is None or row["vector_rank"] >= 1
        assert row["bm25_rank"] is None or row["bm25_rank"] >= 1
        assert row["hybrid_rank"] is None or row["hybrid_rank"] >= 1
        assert set(row["bm25_hits"]) <= {
            f"{paragraph.paper_id}#{paragraph.paragraph_id}" for paragraph in SYNTHETIC_CORPUS
        }
    assert set(result["changes"]) == {
        "hybrid_vs_keyword",
        "hybrid_vs_vector",
        "hybrid_vs_bm25",
    }
    assert set(result["misses"]) == {"keyword", "vector", "bm25", "hybrid"}


def test_report_states_the_synthetic_limitation():
    result = run_evaluation(HashingEmbedding(dimension=64), top_k=3)
    report = render_markdown(result)
    assert "合成" in report
    assert "不代表真实学术语料" in report
    assert "Hit@3" in report
    assert "BM25" in report
    assert "混合" in report
    assert "未命中查询" in report


def test_evaluation_cli_runs_offline(capsys):
    assert main(["--embedding", "hashing", "--json", "--top-k", "3"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["synthetic"] is True
    assert payload["bm25_hit_at_k"] >= 0
