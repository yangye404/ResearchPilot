"""真实论文段落检索评估。

在固定文档快照上调用产品使用的段落排序入口，再按已确认标注计算检索指标。
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

from researchpilot.embeddings import EmbeddingBackend
from researchpilot.errors import EvaluationDataError, RetrievalError
from researchpilot.evaluation_data import (
    EvaluationDataset,
    EvaluationQuery,
    ValidationResult,
    validate_dataset,
)
from researchpilot.fusion import DEFAULT_RRF_K
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.schemas import PaperParagraph
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import ParagraphIndex

STRATEGIES: tuple[str, ...] = ("keyword", "bm25", "vector", "hybrid")
METRIC_KS: tuple[int, ...] = (1, 3, 5)
_ParagraphKey = tuple[str, str]
_Key = TypeVar("_Key", str, _ParagraphKey)


def paragraph_key(paragraph: PaperParagraph) -> str:
    return _format_key((paragraph.paper_id, paragraph.paragraph_id))


def _format_key(key: _ParagraphKey) -> str:
    # Keep existing display anchors while preventing collisions when an ID contains #.
    return "#".join(part.replace("%", "%25").replace("#", "%23") for part in key)


def _dedupe_keys(keys: Sequence[_Key]) -> list[_Key]:
    return list(dict.fromkeys(keys))


def compute_query_metrics(
    ranked_keys: Sequence[_Key],
    relevant_keys: Sequence[_Key],
    *,
    ks: Sequence[int] = METRIC_KS,
) -> dict[str, Any]:
    """计算单条查询的 Hit@K、MRR、Recall@K。

    ``relevant_keys`` 必须至少包含一个已确认相关段落；没有确认标注的查询应在
    调用方排除，不能静默计入分母。重复的候选段落只按第一次排名计算。
    """
    relevant = set(relevant_keys)
    if not relevant:
        raise ValueError("没有已确认相关段落，不能计算该查询的检索指标")
    ranked = _dedupe_keys(ranked_keys)
    rank_map = {key: rank for rank, key in enumerate(ranked, start=1)}
    first_rank = next(
        (rank_map[key] for key in ranked if key in relevant),
        None,
    )

    metrics: dict[str, Any] = {
        "first_relevant_rank": first_rank,
        "mrr": 1.0 / first_rank if first_rank is not None else 0.0,
    }
    for k in ks:
        hits = sum(1 for key in ranked[:k] if key in relevant)
        metrics[f"hits_at_{k}"] = hits
        metrics[f"hit_at_{k}"] = 1.0 if hits else 0.0
        metrics[f"recall_at_{k}"] = hits / len(relevant)
    return metrics


class EvaluationRetriever:
    """适配评估调用约定，排序使用产品的段落检索器。"""

    def __init__(
        self,
        paragraphs: Sequence[PaperParagraph] | CorpusSnapshot,
        embedding: EmbeddingBackend,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int = 20,
        index_dir: str | Path | None = None,
        rebuild_index: bool = False,
    ) -> None:
        if rrf_k < 0:
            raise ValueError("RRF 常数 k 不能为负数")
        if candidate_k < 1:
            raise ValueError("candidate_k 必须大于 0")
        snapshot = (
            paragraphs
            if isinstance(paragraphs, CorpusSnapshot)
            else CorpusSnapshot.from_paragraphs(paragraphs, parser="unspecified")
        )
        self.paragraphs = list(snapshot.paragraphs)
        self.embedding = embedding
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.vector = ParagraphIndex(embedding, storage_dir=index_dir)
        self._retriever = ParagraphRetriever(
            index=self.vector, rrf_k=rrf_k, candidate_k=candidate_k
        )
        self._retriever.prepare(snapshot, force=rebuild_index)
        if self._retriever.index_errors:
            raise RetrievalError(f"真实评估索引不可用：{self._retriever.index_errors}")
        self.bm25 = self._retriever.bm25_index
        self.index_build_ms = self._retriever.index_build_ms

    def search(
        self,
        strategy: str,
        query: str,
        *,
        top_k: int,
        paper_ids: list[str] | None = None,
    ) -> list[PaperParagraph]:
        if strategy not in STRATEGIES and top_k > 0:
            raise ValueError(f"未知检索策略：{strategy}")
        return self._retriever.search(query, mode=strategy, top_k=top_k, paper_ids=paper_ids)


def _strategy_metrics(
    ranked_keys: Sequence[_ParagraphKey],
    confirmed_keys: Sequence[_ParagraphKey],
    candidate_keys: Sequence[_ParagraphKey],
) -> dict[str, Any]:
    ranked = _dedupe_keys(ranked_keys)
    rank_map = {key: rank for rank, key in enumerate(ranked, start=1)}
    return {
        "ranked": [_format_key(key) for key in ranked],
        "relevant_ranks": {_format_key(key): rank_map.get(key) for key in confirmed_keys},
        "candidate_ranks": {_format_key(key): rank_map.get(key) for key in candidate_keys},
        "metrics": compute_query_metrics(ranked, confirmed_keys) if confirmed_keys else None,
    }


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate_metrics(query_rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float]]:
    evaluated = [row for row in query_rows if row["evaluated"]]
    metrics: dict[str, dict[str, float]] = {}
    for strategy in STRATEGIES:
        if not evaluated:
            continue
        metrics[strategy] = {}
        for k in METRIC_KS:
            metrics[strategy][f"hit_at_{k}"] = _mean(
                [row["strategies"][strategy]["metrics"][f"hit_at_{k}"] for row in evaluated]
            )
            metrics[strategy][f"recall_at_{k}"] = _mean(
                [row["strategies"][strategy]["metrics"][f"recall_at_{k}"] for row in evaluated]
            )
        metrics[strategy]["mrr"] = _mean(
            [row["strategies"][strategy]["metrics"]["mrr"] for row in evaluated]
        )
    return metrics


def _category_metrics(
    query_rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    evaluated = [row for row in query_rows if row["evaluated"]]
    categories: dict[str, dict[str, Any]] = {}
    for category in sorted({row["category"] for row in evaluated}):
        group = [row for row in evaluated if row["category"] == category]
        categories[category] = {
            "query_count": len(group),
            "metrics": _aggregate_metrics(group),
        }
    return categories


def _changes(metrics: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    if not metrics:
        return {}
    result: dict[str, dict[str, float]] = {}
    pairs = (
        ("hybrid", "keyword"),
        ("hybrid", "bm25"),
        ("hybrid", "vector"),
        ("bm25", "keyword"),
        ("vector", "keyword"),
        ("vector", "bm25"),
    )
    for left, right in pairs:
        result[f"{left}_vs_{right}"] = {
            key: metrics[left][key] - metrics[right][key]
            for key in (
                "hit_at_1",
                "hit_at_3",
                "hit_at_5",
                "mrr",
                "recall_at_3",
                "recall_at_5",
            )
        }
    return result


def _misses(query_rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    evaluated = [row for row in query_rows if row["evaluated"]]
    result: dict[str, dict[str, list[str]]] = {}
    for strategy in STRATEGIES:
        result[strategy] = {}
        for k in METRIC_KS:
            result[strategy][f"at_{k}"] = [
                row["query_id"]
                for row in evaluated
                if row["strategies"][strategy]["metrics"][f"hit_at_{k}"] == 0.0
            ]
        result[strategy]["not_in_candidates"] = [
            row["query_id"]
            for row in evaluated
            if row["strategies"][strategy]["metrics"]["first_relevant_rank"] is None
        ]
    return result


def run_real_evaluation(
    dataset: EvaluationDataset,
    embedding: EmbeddingBackend,
    *,
    top_k: int = 5,
    candidate_k: int = 20,
    rrf_k: int = DEFAULT_RRF_K,
    validation: ValidationResult | None = None,
    paper_ids: Sequence[str] | None = None,
    index_dir: str | Path | None = None,
    rebuild_index: bool = False,
) -> dict[str, Any]:
    """在真实评估数据集上运行四种策略。

    只有 ``confirmed`` 标注进入指标；没有 confirmed 标注的查询会记录为
    ``unscored`` 并从所有聚合指标的分母中排除。检索异常会向上抛出，不会生成
    伪造的指标。
    """
    if top_k < max(METRIC_KS):
        raise ValueError(f"真实评估至少需要 top_k >= {max(METRIC_KS)}")
    if candidate_k < top_k:
        raise ValueError("candidate_k 不能小于 top_k")
    if rrf_k < 0:
        raise ValueError("RRF 常数 k 不能为负数")

    validation = validation or validate_dataset(dataset)
    if not validation.valid:
        details = "；".join(issue.message for issue in validation.errors[:8])
        raise EvaluationDataError(f"评估数据校验失败：{details}")

    started = time.perf_counter()
    scope = set(paper_ids or ())
    dataset_ids = {record.paper.paper_id for record in dataset.papers}
    if unknown := scope - dataset_ids:
        raise EvaluationDataError(f"评估范围包含未知论文：{'、'.join(sorted(unknown))}")
    included_papers = scope or dataset_ids
    corpus_papers = [
        record for record in dataset.papers if record.paper.paper_id in included_papers
    ]
    snapshot = CorpusSnapshot.from_documents(
        record.as_fulltext_document() for record in corpus_papers
    )
    if not snapshot.paragraphs:
        raise EvaluationDataError("评估范围内没有可用的全文段落")
    retriever = EvaluationRetriever(
        snapshot,
        embedding,
        rrf_k=rrf_k,
        candidate_k=candidate_k,
        index_dir=index_dir,
        rebuild_index=rebuild_index,
    )

    query_rows: list[dict[str, Any]] = []
    search_times: dict[str, list[float]] = {strategy: [] for strategy in STRATEGIES}
    search_paper_ids = sorted(scope) if scope else None
    for query in dataset.queries:
        confirmed = [
            (label.paper_id, label.paragraph_id)
            for label in query.relevant
            if label.status == "confirmed" and label.paper_id in included_papers
        ]
        candidates = [
            (label.paper_id, label.paragraph_id)
            for label in query.relevant
            if label.status == "candidate" and label.paper_id in included_papers
        ]
        evaluated = bool(confirmed)
        strategies: dict[str, Any] = {}
        for strategy in STRATEGIES:
            query_started = time.perf_counter()
            hits = retriever.search(strategy, query.text, top_k=top_k, paper_ids=search_paper_ids)
            elapsed_ms = (time.perf_counter() - query_started) * 1000
            search_times[strategy].append(elapsed_ms)
            ranked_keys = [(paragraph.paper_id, paragraph.paragraph_id) for paragraph in hits]
            strategies[strategy] = _strategy_metrics(ranked_keys, confirmed, candidates)
            strategies[strategy]["elapsed_ms"] = round(elapsed_ms, 3)
        query_rows.append(
            {
                "query_id": query.query_id,
                "text": query.text,
                "category": query.category,
                "notes": query.notes,
                "confirmed_relevant": [_format_key(key) for key in confirmed],
                "candidate_relevant": [_format_key(key) for key in candidates],
                "evaluated": evaluated,
                "strategies": strategies,
            }
        )

    metrics = _aggregate_metrics(query_rows)
    total_ms = (time.perf_counter() - started) * 1000
    status = "completed" if metrics else "no_scored_queries"
    evaluated_ids = [row["query_id"] for row in query_rows if row["evaluated"]]
    unscored_ids = [row["query_id"] for row in query_rows if not row["evaluated"]]

    return {
        "schema_version": 1,
        "real": True,
        "status": status,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "retrieval_snapshot": snapshot.metadata(),
        "dataset": {
            "name": dataset.name,
            "version": dataset.version,
            "description": dataset.description,
            "license": dataset.license,
            "annotation_protocol": dataset.annotation_protocol,
            "source_path": dataset.source_path,
            "fingerprint": dataset.dataset_sha256,
            "corpus_sha256": dataset.corpus_sha256,
            "queries_sha256": dataset.queries_sha256,
            "paper_count": len(corpus_papers),
            "paragraph_count": len(snapshot.paragraphs),
            "query_count": len(dataset.queries),
            "parsers": sorted(
                {f"{paper.parser} {paper.parser_version}" for paper in corpus_papers}
            ),
            "evaluated_query_count": len(evaluated_ids),
            "unscored_query_count": len(unscored_ids),
            "confirmed_label_count": sum(len(row["confirmed_relevant"]) for row in query_rows),
            "candidate_label_count": sum(len(row["candidate_relevant"]) for row in query_rows),
            "papers_without_paragraphs": [
                paper_id
                for paper_id in validation.papers_without_paragraphs
                if paper_id in included_papers
            ],
            "parse_failures": [
                paper_id for paper_id in validation.parse_failures if paper_id in included_papers
            ],
            "empty_text_papers": [
                paper_id for paper_id in validation.empty_text_papers if paper_id in included_papers
            ],
            "unavailable_papers": [
                paper_id
                for paper_id in validation.unavailable_papers
                if paper_id in included_papers
            ],
        },
        "config": {
            "embedding": embedding.name,
            "embedding_kind": ("hashing" if embedding.name.startswith("hashing-") else "external"),
            "dimension": embedding.dimension,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "metrics_k": list(METRIC_KS),
            "paper_ids": search_paper_ids,
            "bm25": {
                "variant": "BM25L",
                "k1": retriever.bm25.k1,
                "b": retriever.bm25.b,
            },
            "vector_index": "faiss.IndexFlatIP",
        },
        "runtime": {
            "index_build_ms": retriever.index_build_ms,
            "total_ms": round(total_ms, 3),
            "strategies": {
                strategy: {
                    "total_ms": round(sum(search_times[strategy]), 3),
                    "mean_ms": round(_mean(search_times[strategy]), 3),
                }
                for strategy in STRATEGIES
            },
        },
        "validation": validation.model_dump(mode="json"),
        "metrics": metrics,
        "categories": _category_metrics(query_rows),
        "changes": _changes(metrics),
        "misses": _misses(query_rows),
        "unscored_query_ids": unscored_ids,
        "queries": query_rows,
    }


def _rank_text(value: int | None, *, evaluated: bool) -> str:
    if not evaluated:
        return "未评估"
    return str(value) if value is not None else "未命中"


def render_real_markdown(result: dict[str, Any]) -> str:
    """渲染真实语料评估的 Markdown 报告。"""
    dataset = result["dataset"]
    config = result["config"]
    runtime = result["runtime"]
    snapshot = result.get("retrieval_snapshot")
    top_k = config["top_k"]
    paper_ids = config.get("paper_ids")
    lines = [
        "# 真实论文段落检索评估",
        "",
        "> 只有 `confirmed` 标注参与指标计算；`candidate` 标注仅用于复核，不代表人工真值。",
        "",
        "## 数据与运行信息",
        "",
        f"- **数据集**：`{dataset['name']}` v`{dataset['version']}`",
        f"- **描述**：{dataset['description'] or '未提供'}",
        f"- **数据许可**：{dataset['license'] or '未在清单中提供'}",
        f"- **标注协议**：{dataset['annotation_protocol'] or '未在清单中提供'}",
        f"- **数据路径**：`{dataset['source_path']}`",
        f"- **数据集指纹**：`{dataset['fingerprint']}`",
        *([f"- **文档快照**：`{snapshot['snapshot_id']}`"] if snapshot else []),
        *([f"- **论文范围**：{'、'.join(paper_ids)}"] if paper_ids else []),
        f"- **语料/查询 SHA-256**：`{dataset['corpus_sha256']}` / `{dataset['queries_sha256']}`",
        f"- **规模**：{dataset['paper_count']} 篇论文，"
        f"{dataset['paragraph_count']} 段，{dataset['query_count']} 条查询；"
        f"已确认标注 {dataset['confirmed_label_count']} 条，"
        f"候选标注 {dataset['candidate_label_count']} 条",
        f"- **解析器**：{('；'.join(dataset['parsers']) if dataset['parsers'] else '未提供')}",
        f"- **计分查询**：{dataset['evaluated_query_count']} 条；"
        f"未计分查询：{dataset['unscored_query_count']} 条",
        f"- **嵌入模型**：`{config['embedding']}`（{config['dimension']} 维，"
        f"{config['embedding_kind']}）",
        f"- **参数**：top_k={top_k}（最终排名条数），"
        f"candidate_k={config['candidate_k']}（混合检索每路候选数），"
        f"RRF k={config['rrf_k']}",
        f"- **索引配置**：FAISS `IndexFlatIP`；BM25L "
        f"(k1={config['bm25']['k1']}, b={config['bm25']['b']})",
        f"- **生成时间**：{result['generated_at']}",
        f"- **索引构建耗时**：BM25 {runtime['index_build_ms']['bm25']}ms，"
        f"vector {runtime['index_build_ms']['vector']}ms；"
        f"总耗时 {runtime['total_ms']}ms",
        "",
    ]
    if config["embedding_kind"] == "hashing":
        lines.extend(
            [
                "> **注意**：当前使用 Hashing 后端，只能验证评估管线，"
                "不代表 BGE 或任何语义模型的真实检索效果。",
                "",
            ]
        )
    if dataset["papers_without_paragraphs"]:
        lines.append(
            "- **无可用全文段落的论文**：" + "、".join(dataset["papers_without_paragraphs"])
        )
        lines.append("")
    if dataset["parse_failures"]:
        lines.append("- **解析失败**：" + "、".join(dataset["parse_failures"]))
    if dataset["empty_text_papers"]:
        lines.append("- **空文本论文**：" + "、".join(dataset["empty_text_papers"]))
    if dataset["unavailable_papers"]:
        lines.append("- **全文不可用论文**：" + "、".join(dataset["unavailable_papers"]))
    if dataset["parse_failures"] or dataset["empty_text_papers"] or dataset["unavailable_papers"]:
        lines.append("")

    warnings = result["validation"].get("warnings") or []
    lines.extend(["## 数据校验", ""])
    if warnings:
        for issue in warnings[:20]:
            lines.append(f"- 警告 `{issue['code']}`：{issue['message']}")
    else:
        lines.append("- 未发现警告。")
    lines.extend(["", "## 指标定义", ""])
    lines.extend(
        [
            "- **Hit@K**：前 K 条候选中至少有一个该查询的 confirmed 相关段落。",
            f"- **MRR@{top_k}**：前 {top_k} 条中首个 confirmed 相关段落排名的倒数，未命中为 0。",
            "- **Recall@K**：前 K 条中命中的 confirmed 相关段落数 / "
            "该查询全部 confirmed 相关段落数。",
            "- 没有任何 confirmed 相关段落的查询不进入 Hit@K、MRR、Recall@K "
            "任何聚合指标的分母，并在报告末尾单独列出。",
            "- 所有策略使用同一份段落快照、同一批查询与同一组 confirmed 标注；"
            "candidate 标注不参与指标。",
            "",
        ]
    )

    if result["status"] == "no_scored_queries":
        lines.extend(
            [
                "## 评估结果",
                "",
                "> **未计算指标**：当前数据集没有任何 confirmed 相关段落。"
                "这不是“分数为 0”，而是没有可用于计分的真值。",
                "",
            ]
        )
    else:
        metrics = result["metrics"]
        lines.extend(
            [
                "## 评估结果",
                "",
                f"| 策略 | Hit@1 | Hit@3 | Hit@5 | MRR@{top_k} | Recall@3 | Recall@5 |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for strategy in STRATEGIES:
            values = metrics[strategy]
            lines.append(
                f"| {strategy} | {values['hit_at_1']:.2f} | {values['hit_at_3']:.2f} | "
                f"{values['hit_at_5']:.2f} | {values['mrr']:.2f} | "
                f"{values['recall_at_3']:.2f} | {values['recall_at_5']:.2f} |"
            )
        lines.extend(["", "### 策略间指标变化", ""])
        lines.extend(
            [
                f"| 对比 | ΔHit@3 | ΔMRR@{top_k} | ΔRecall@3 |",
                "| --- | --- | --- | --- |",
            ]
        )
        for label, change in result["changes"].items():
            left, right = label.split("_vs_", 1)
            lines.append(
                f"| {left} vs {right} | {change['hit_at_3']:+.2f} | "
                f"{change['mrr']:+.2f} | "
                f"{change['recall_at_3']:+.2f} |"
            )
        lines.append("")

    lines.extend(["## 查询类别维度", ""])
    if result["categories"]:
        lines.extend(
            [
                "| 类别 | 查询数 | 策略 | Hit@1 | Hit@3 | Hit@5 | "
                f"MRR@{top_k} | Recall@3 | Recall@5 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for category, item in result["categories"].items():
            for strategy in STRATEGIES:
                values = item["metrics"][strategy]
                lines.append(
                    f"| {category} | {item['query_count']} | {strategy} | "
                    f"{values['hit_at_1']:.2f} | {values['hit_at_3']:.2f} | "
                    f"{values['hit_at_5']:.2f} | {values['mrr']:.2f} | "
                    f"{values['recall_at_3']:.2f} | {values['recall_at_5']:.2f} |"
                )
    else:
        lines.append("- 没有可计分查询，无法按类别汇总。")
    lines.extend(["", "## 逐查询结果", ""])
    if result["queries"]:
        lines.extend(
            [
                "| 查询 | 类别 | 策略 | 首个相关排名 | Hit@3 | Hit@5 | Recall@3 | Recall@5 |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for row in result["queries"]:
            evaluated = row["evaluated"]
            for strategy in STRATEGIES:
                item = row["strategies"][strategy]
                metrics = item.get("metrics") or {}
                lines.append(
                    f"| {row['query_id']} | {row['category']} | {strategy} | "
                    f"{_rank_text(metrics.get('first_relevant_rank'), evaluated=evaluated)} | "
                    f"{metrics.get('hit_at_3', '—')} | "
                    f"{metrics.get('hit_at_5', '—')} | "
                    f"{metrics.get('recall_at_3', '—')} | "
                    f"{metrics.get('recall_at_5', '—')} |"
                )
    else:
        lines.append("- 无查询。")

    lines.extend(["", "## 未命中查询", ""])
    if result["status"] == "no_scored_queries":
        lines.append("- 没有计分查询。")
    else:
        for strategy in STRATEGIES:
            misses = result["misses"][strategy]
            hit_parts = [
                f"Hit@{k} 未命中 " + ("、".join(misses[f"at_{k}"]) if misses[f"at_{k}"] else "无")
                for k in METRIC_KS
            ]
            lines.append(
                f"- **{strategy}**："
                + "；".join(hit_parts)
                + f"；最终前 {top_k} 条无相关段落 "
                + ("、".join(misses["not_in_candidates"]) if misses["not_in_candidates"] else "无")
            )

    lines.extend(["", "## 未计分查询", ""])
    if result["unscored_query_ids"]:
        for query_id in result["unscored_query_ids"]:
            row = next(
                (item for item in result["queries"] if item["query_id"] == query_id),
                None,
            )
            candidate_count = len(row["candidate_relevant"]) if row else 0
            lines.append(
                f"- `{query_id}`：没有 confirmed 相关段落，已排除；候选标注 {candidate_count} 条。"
            )
    else:
        lines.append("- 无。")
    lines.extend(
        [
            "",
            "> 完整逐查询候选列表、每个 confirmed 段落的排名和 candidate 排名"
            "见 JSON 结果的 `queries[].strategies`。",
        ]
    )
    return "\n".join(lines) + "\n"


def query_by_id(dataset: EvaluationDataset, query_id: str) -> EvaluationQuery:
    """测试/人工复核辅助：按 ID 取查询。"""
    for query in dataset.queries:
        if query.query_id == query_id:
            return query
    raise KeyError(query_id)


__all__ = [
    "METRIC_KS",
    "STRATEGIES",
    "EvaluationRetriever",
    "compute_query_metrics",
    "paragraph_key",
    "query_by_id",
    "render_real_markdown",
    "run_real_evaluation",
]
