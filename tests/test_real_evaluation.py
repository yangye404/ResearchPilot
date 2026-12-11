"""真实语料评估管线、指标和报告测试（使用明确测试夹具）。"""

from __future__ import annotations

import json
from unittest import mock

import pytest

from evaluation_helpers import default_queries, write_dataset
from researchpilot.embeddings import HashingEmbedding
from researchpilot.errors import EvaluationDataError
from researchpilot.evaluation import main
from researchpilot.evaluation_data import load_dataset, validate_dataset
from researchpilot.real_evaluation import (
    STRATEGIES,
    compute_query_metrics,
    render_real_markdown,
    run_real_evaluation,
)


def test_metrics_hit_mrr_recall_with_multiple_relevant_paragraphs():
    metrics = compute_query_metrics(
        ["p#1", "p#2", "p#3", "p#4"],
        ["p#2", "p#4"],
    )

    assert metrics["hit_at_1"] == 0.0
    assert metrics["hit_at_3"] == 1.0
    assert metrics["hit_at_5"] == 1.0
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["recall_at_3"] == pytest.approx(0.5)
    assert metrics["recall_at_5"] == pytest.approx(1.0)


def test_metrics_dedupe_candidate_paragraphs():
    metrics = compute_query_metrics(
        ["p#1", "p#1", "p#2"],
        ["p#2"],
    )

    assert metrics["first_relevant_rank"] == 2
    assert metrics["mrr"] == pytest.approx(0.5)
    assert metrics["recall_at_3"] == 1.0


def test_metrics_reject_empty_relevance():
    with pytest.raises(ValueError):
        compute_query_metrics(["p#1"], [])


def test_metrics_no_hit_is_zero_not_none():
    metrics = compute_query_metrics(["p#1", "p#2"], ["p#9"])

    assert metrics["first_relevant_rank"] is None
    assert metrics["hit_at_5"] == 0.0
    assert metrics["mrr"] == 0.0
    assert metrics["recall_at_5"] == 0.0


def test_real_evaluation_runs_four_strategies_and_keeps_rankings(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    validation = validate_dataset(dataset)
    result = run_real_evaluation(
        dataset,
        HashingEmbedding(64),
        top_k=5,
        candidate_k=20,
        validation=validation,
    )

    assert result["real"] is True
    assert result["status"] == "completed"
    assert set(result["metrics"]) == set(STRATEGIES)
    assert result["dataset"]["evaluated_query_count"] == 4
    assert result["dataset"]["unscored_query_count"] == 1
    assert "q-candidate-only" in result["unscored_query_ids"]
    assert result["retrieval_snapshot"]["paragraph_count"] == result["dataset"]["paragraph_count"]
    assert len(result["retrieval_snapshot"]["snapshot_id"]) == 64
    for row in result["queries"]:
        assert set(row["strategies"]) == set(STRATEGIES)
        for strategy in STRATEGIES:
            item = row["strategies"][strategy]
            assert len(item["ranked"]) <= 5
            assert "relevant_ranks" in item
            assert "candidate_ranks" in item
            assert item["elapsed_ms"] >= 0
    assert result["categories"]
    assert result["changes"]
    assert result["runtime"]["index_build_ms"]["bm25"] >= 0
    assert result["runtime"]["total_ms"] >= 0


def test_single_paper_scope_limits_the_snapshot_and_scoring(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    result = run_real_evaluation(
        dataset,
        HashingEmbedding(64),
        top_k=5,
        candidate_k=20,
        paper_ids=["test-paper-a"],
    )

    assert result["dataset"]["paper_count"] == 1
    assert result["status"] == "completed"
    assert result["config"]["paper_ids"] == ["test-paper-a"]
    papers = result["retrieval_snapshot"]["documents"]
    assert [doc["paper_id"] for doc in papers] == ["test-paper-a"]
    assert all(
        anchor.startswith("test-paper-a#")
        for row in result["queries"]
        for strategy in row["strategies"].values()
        for anchor in strategy["ranked"]
    )


def test_candidate_labels_do_not_enter_metrics(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    result = run_real_evaluation(
        dataset,
        HashingEmbedding(64),
        top_k=5,
        candidate_k=20,
    )
    candidate_row = next(row for row in result["queries"] if row["query_id"] == "q-candidate-only")

    assert candidate_row["evaluated"] is False
    assert candidate_row["confirmed_relevant"] == []
    assert candidate_row["candidate_relevant"]
    assert all(item["metrics"] is None for item in candidate_row["strategies"].values())
    assert "q-candidate-only" not in {
        query_id
        for misses in result["misses"].values()
        for query_ids in misses.values()
        for query_id in query_ids
    }


def test_no_confirmed_labels_returns_no_scored_queries(tmp_path):
    queries = [
        {
            **default_queries()[4],
            "query_id": "q-only-candidate",
        }
    ]
    dataset = load_dataset(write_dataset(tmp_path / "data", queries=queries))
    result = run_real_evaluation(
        dataset,
        HashingEmbedding(64),
        top_k=5,
        candidate_k=20,
    )

    assert result["status"] == "no_scored_queries"
    assert result["metrics"] == {}
    assert result["unscored_query_ids"] == ["q-only-candidate"]
    assert "未计算指标" in render_real_markdown(result)


def test_empty_corpus_fails_validation(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data", papers=[]))
    with pytest.raises(EvaluationDataError):
        run_real_evaluation(dataset, HashingEmbedding(64))


def test_retrieval_failure_is_not_silently_converted_to_empty(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    with (
        mock.patch(
            "researchpilot.bm25.BM25Index.search",
            side_effect=RuntimeError("boom"),
        ),
        pytest.raises(RuntimeError),
    ):
        run_real_evaluation(
            dataset,
            HashingEmbedding(64),
            top_k=5,
            candidate_k=20,
        )


def test_real_markdown_contains_provenance_and_query_ranks(tmp_path):
    dataset = load_dataset(write_dataset(tmp_path / "data"))
    result = run_real_evaluation(
        dataset,
        HashingEmbedding(64),
        top_k=5,
        candidate_k=20,
    )
    report = render_real_markdown(result)

    assert "真实论文段落检索评估" in report
    assert dataset.dataset_sha256 in report
    assert result["retrieval_snapshot"]["snapshot_id"] in report
    assert "Hit@5" in report
    assert "MRR@5" in report
    assert "Recall@3" in report
    assert "q-candidate-only" in report
    assert "未计分查询" in report
    assert "Hashing 后端" in report


def test_report_and_json_output(tmp_path, capsys):
    dataset_dir = write_dataset(tmp_path / "data")
    out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--embedding",
                "hashing",
                "--out",
                str(out),
                "--json-out",
                str(json_out),
            ]
        )
        == 0
    )
    assert out.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["status"] == "completed"
    assert payload["dataset"]["name"] == dataset_dir.name
    assert "真实论文段落检索评估" in out.read_text(encoding="utf-8")


def test_validate_only_cli_does_not_load_embedding(tmp_path, capsys):
    dataset_dir = write_dataset(tmp_path / "data")
    with mock.patch(
        "researchpilot.evaluation._build_embedding",
        side_effect=AssertionError("validate-only 不应加载模型"),
    ):
        assert (
            main(
                [
                    "--dataset",
                    str(dataset_dir),
                    "--validate-only",
                    "--json",
                ]
            )
            == 0
        )
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert len(payload["dataset"]["fingerprint"]) == 64


def test_invalid_dataset_cli_returns_data_error(tmp_path, capsys):
    queries = default_queries()
    queries[0]["relevant"][0]["paragraph_id"] = "p9999"
    dataset_dir = write_dataset(tmp_path / "data", queries=queries)

    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--embedding",
                "hashing",
            ]
        )
        == 2
    )
    assert "数据错误" in capsys.readouterr().err


def test_validate_only_invalid_dataset_returns_two(tmp_path, capsys):
    queries = default_queries()
    queries[0]["relevant"][0]["paragraph_id"] = "p9999"
    dataset_dir = write_dataset(tmp_path / "data", queries=queries)

    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--validate-only",
            ]
        )
        == 2
    )
    assert "unknown_relevance_paragraph" in capsys.readouterr().out


def test_top_k_below_five_is_rejected(tmp_path, capsys):
    dataset_dir = write_dataset(tmp_path / "data")
    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--embedding",
                "hashing",
                "--top-k",
                "3",
            ]
        )
        == 2
    )
    assert "top-k 5" in capsys.readouterr().err


def test_candidate_k_below_top_k_is_rejected(tmp_path, capsys):
    dataset_dir = write_dataset(tmp_path / "data")
    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--embedding",
                "hashing",
                "--top-k",
                "5",
                "--candidate-k",
                "3",
            ]
        )
        == 2
    )
    assert "candidate-k" in capsys.readouterr().err


def test_real_evaluation_refuses_to_overwrite_synthetic_report(tmp_path, capsys):
    dataset_dir = write_dataset(tmp_path / "data")
    assert (
        main(
            [
                "--dataset",
                str(dataset_dir),
                "--embedding",
                "hashing",
                "--out",
                "reports/retrieval_eval_bge.md",
            ]
        )
        == 2
    )
    assert "拒绝覆盖" in capsys.readouterr().err
