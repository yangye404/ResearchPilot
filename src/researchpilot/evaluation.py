"""段落检索质量的小型离线评估。

语料是**人工合成的英文段落**，不是真实论文。它只用来检查检索管线是否
按预期工作，不能代表真实学术语料上的性能。

四种策略均调用产品检索使用的同一段落排序入口。
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from researchpilot.embeddings import EmbeddingBackend
from researchpilot.errors import RetrievalError
from researchpilot.fusion import DEFAULT_RRF_K
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.paragraph_retrieval import keyword_rank as keyword_rank
from researchpilot.schemas import PaperParagraph
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import ParagraphIndex

SYNTHETIC_NOTE = (
    "语料为人工合成段落（非真实论文），仅用于验证检索管线，不代表真实学术语料上的性能。"
)


def _p(paper_id: str, paragraph_id: str, section: str, page: int, text: str) -> PaperParagraph:
    return PaperParagraph(
        paper_id=paper_id,
        paragraph_id=paragraph_id,
        section=section,
        page_start=page,
        page_end=page,
        text=text,
    )


SYNTHETIC_CORPUS: list[PaperParagraph] = [
    _p(
        "syn-a",
        "p0001",
        "abstract",
        1,
        "We detect wildfire smoke in surveillance video using a light-weight network.",
    ),
    _p(
        "syn-a",
        "p0002",
        "method",
        3,
        "A temporal attention module aggregates frames so that slow-moving plumes remain visible.",
    ),
    _p(
        "syn-a",
        "p0003",
        "experiments",
        5,
        "On SmokeBench the detector reaches 94.2 percent accuracy at 12 frames per second.",
    ),
    _p(
        "syn-b",
        "p0001",
        "abstract",
        1,
        "We study smoke recognition when only a few annotated frames are available.",
    ),
    _p(
        "syn-b",
        "p0002",
        "method",
        3,
        "A vision transformer is fine-tuned with weak supervision and pseudo labels.",
    ),
    _p(
        "syn-b",
        "p0003",
        "results",
        6,
        "Accuracy drops by 3.1 points when the annotation budget is halved.",
    ),
    _p(
        "syn-c",
        "p0001",
        "method",
        2,
        "We quantize the backbone to int8 and prune redundant channels for embedded GPUs.",
    ),
    _p(
        "syn-c",
        "p0002",
        "discussion",
        4,
        "Latency improves, but quantization slightly reduces recall on small plumes.",
    ),
]


@dataclass(frozen=True, slots=True)
class EvalQuery:
    query: str
    expected: tuple[tuple[str, str], ...]
    kind: str


EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery(
        "How do systems keep track of slowly spreading clouds of smoke across "
        "consecutive pictures?",
        (("syn-a", "p0002"),),
        "semantic_paraphrase",
    ),
    EvalQuery(
        "What happens to detection quality when annotated examples are scarce?",
        (("syn-b", "p0001"), ("syn-b", "p0003")),
        "semantic_paraphrase",
    ),
    EvalQuery(
        "Which compression steps make vision models cheaper to run on embedded hardware?",
        (("syn-c", "p0001"),),
        "semantic_paraphrase",
    ),
    EvalQuery(
        "What accuracy does the smoke detector reach and at what speed?",
        (("syn-a", "p0003"),),
        "term_match",
    ),
    EvalQuery(
        "Temporal attention for smoke detection",
        (("syn-a", "p0002"),),
        "term_match",
    ),
    EvalQuery(
        "What trade-offs appear when smoke detectors run on small devices?",
        (("syn-c", "p0001"), ("syn-c", "p0002")),
        "cross_paper",
    ),
]


def _hit(paragraphs: list[PaperParagraph], expected: tuple[tuple[str, str], ...]) -> bool:
    return any((paragraph.paper_id, paragraph.paragraph_id) in expected for paragraph in paragraphs)


def _rank_of(paragraphs: list[PaperParagraph], expected: tuple[tuple[str, str], ...]) -> int | None:
    for position, paragraph in enumerate(paragraphs, start=1):
        if (paragraph.paper_id, paragraph.paragraph_id) in expected:
            return position
    return None


def run_evaluation(
    embedding: EmbeddingBackend,
    *,
    top_k: int = 3,
    rrf_k: int = DEFAULT_RRF_K,
    candidate_k: int | None = None,
    index_dir: str | Path | None = None,
    rebuild_index: bool = False,
) -> dict[str, Any]:
    """在同一份合成语料上对比 keyword / vector / bm25 / hybrid。"""
    if top_k < 1:
        raise ValueError("top_k 必须大于 0")
    if candidate_k is not None and candidate_k < 1:
        raise ValueError("candidate_k 必须大于 0")
    snapshot = CorpusSnapshot.from_paragraphs(SYNTHETIC_CORPUS, parser="synthetic")
    pool = max(top_k, min(candidate_k or 20, len(snapshot.paragraphs)))
    retriever = ParagraphRetriever(
        index=ParagraphIndex(embedding, storage_dir=index_dir), rrf_k=rrf_k, candidate_k=pool
    )
    retriever.prepare(snapshot, force=rebuild_index)
    if retriever.index_errors:
        raise RetrievalError(f"合成评估索引不可用：{retriever.index_errors}")
    rows: list[dict[str, Any]] = []
    for item in EVAL_QUERIES:
        keyword_hits = retriever.search(item.query, mode="keyword", top_k=top_k)
        vector_hits = retriever.search(item.query, mode="vector", top_k=top_k)
        bm25_hits = retriever.search(item.query, mode="bm25", top_k=top_k)
        hybrid_hits = retriever.search(item.query, mode="hybrid", top_k=top_k)
        rows.append(
            {
                "query": item.query,
                "kind": item.kind,
                "expected": [f"{paper}#{paragraph}" for paper, paragraph in item.expected],
                "keyword_rank": _rank_of(keyword_hits, item.expected),
                "vector_rank": _rank_of(vector_hits, item.expected),
                "bm25_rank": _rank_of(bm25_hits, item.expected),
                "hybrid_rank": _rank_of(hybrid_hits, item.expected),
                "keyword_hits": [f"{p.paper_id}#{p.paragraph_id}" for p in keyword_hits],
                "vector_hits": [f"{p.paper_id}#{p.paragraph_id}" for p in vector_hits],
                "bm25_hits": [f"{p.paper_id}#{p.paragraph_id}" for p in bm25_hits],
                "hybrid_hits": [f"{p.paper_id}#{p.paragraph_id}" for p in hybrid_hits],
                "keyword_hit": _hit(keyword_hits, item.expected),
                "vector_hit": _hit(vector_hits, item.expected),
                "bm25_hit": _hit(bm25_hits, item.expected),
                "hybrid_hit": _hit(hybrid_hits, item.expected),
            }
        )

    total = len(rows) or 1
    metrics: dict[str, dict[str, float]] = {}
    for strategy in ("keyword", "vector", "bm25", "hybrid"):
        hit_rate = sum(1 for row in rows if row[f"{strategy}_hit"]) / total
        metrics[strategy] = {
            "hit_at_k": hit_rate,
            "mrr": _mrr(rows, f"{strategy}_rank"),
        }

    result: dict[str, Any] = {
        "synthetic": True,
        "note": SYNTHETIC_NOTE,
        "model": embedding.name,
        "dimension": embedding.dimension,
        "top_k": top_k,
        "candidate_k": pool,
        "rrf_k": rrf_k,
        "corpus_size": len(snapshot.paragraphs),
        "retrieval_snapshot": snapshot.metadata(),
        "queries": rows,
        "metrics": metrics,
        "changes": {
            f"hybrid_vs_{strategy}": {
                "hit_at_k": metrics["hybrid"]["hit_at_k"] - metrics[strategy]["hit_at_k"],
                "mrr": metrics["hybrid"]["mrr"] - metrics[strategy]["mrr"],
            }
            for strategy in ("keyword", "vector", "bm25")
        },
        "misses": {
            strategy: [row["query"] for row in rows if not row[f"{strategy}_hit"]]
            for strategy in ("keyword", "vector", "bm25", "hybrid")
        },
    }
    for strategy, values in metrics.items():
        result[f"{strategy}_hit_at_k"] = values["hit_at_k"]
        result[f"{strategy}_mrr"] = values["mrr"]
    return result


def _mrr(rows: list[dict[str, Any]], field: str) -> float:
    total = 0.0
    for row in rows:
        rank = row.get(field)
        if isinstance(rank, int):
            total += 1.0 / rank
    return total / (len(rows) or 1)


def render_markdown(result: dict[str, Any]) -> str:
    top_k = result["top_k"]
    snapshot = result.get("retrieval_snapshot")
    lines = [
        "# 段落检索评估（合成语料）",
        "",
        f"> {result['note']}",
        "",
        f"- 模型：`{result['model']}`（{result['dimension']} 维）",
        *([f"- 文档快照：`{snapshot['snapshot_id']}`"] if snapshot else []),
        f"- 语料：{result['corpus_size']} 段；"
        f"查询：{len(result['queries'])} 条；k={top_k}；"
        f"候选池={result['candidate_k']}；RRF k={result['rrf_k']}",
        f"- Hit@{top_k}：关键词 {result['keyword_hit_at_k']:.2f} | "
        f"BM25 {result['bm25_hit_at_k']:.2f} | "
        f"向量 {result['vector_hit_at_k']:.2f} | "
        f"混合 {result['hybrid_hit_at_k']:.2f}",
        f"- MRR：关键词 {result['keyword_mrr']:.2f} | "
        f"BM25 {result['bm25_mrr']:.2f} | "
        f"向量 {result['vector_mrr']:.2f} | "
        f"混合 {result['hybrid_mrr']:.2f}",
        "",
        f"Hit@{top_k} 表示前 {top_k} 条中是否至少出现一个标注相关段落；"
        "MRR 是第一条相关段落排名的倒数均值，越接近 1 越好。",
        "",
        "混合检索相对单路的变化：",
        f"- 对比关键词：Hit@{top_k} {result['changes']['hybrid_vs_keyword']['hit_at_k']:+.2f}，"
        f"MRR {result['changes']['hybrid_vs_keyword']['mrr']:+.2f}",
        f"- 对比 BM25：Hit@{top_k} {result['changes']['hybrid_vs_bm25']['hit_at_k']:+.2f}，"
        f"MRR {result['changes']['hybrid_vs_bm25']['mrr']:+.2f}",
        f"- 对比向量：Hit@{top_k} {result['changes']['hybrid_vs_vector']['hit_at_k']:+.2f}，"
        f"MRR {result['changes']['hybrid_vs_vector']['mrr']:+.2f}",
        "",
        "| 查询 | 类型 | 关键词 | BM25 | 向量 | 混合 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in result["queries"]:
        ranks = [
            row[f"{strategy}_rank"] if row[f"{strategy}_rank"] else "未命中"
            for strategy in ("keyword", "bm25", "vector", "hybrid")
        ]
        lines.append(
            f"| {row['query'][:60]} | {row['kind']} | "
            + " | ".join(str(rank) for rank in ranks)
            + " |"
        )
    lines.extend(["", "**未命中查询**", ""])
    for strategy in ("keyword", "vector", "bm25", "hybrid"):
        misses = result["misses"][strategy]
        lines.append(f"- {strategy}：" + ("；".join(misses) if misses else "无"))
    return "\n".join(lines) + "\n"


def _build_embedding(embedding_kind: str, args: Any) -> EmbeddingBackend:
    if embedding_kind == "bge":
        from researchpilot.embeddings import DEFAULT_MODEL, BGEEmbedding

        return BGEEmbedding(
            model_name=args.model or DEFAULT_MODEL,
            device=args.device,
        )
    from researchpilot.embeddings import HashingEmbedding

    return HashingEmbedding(dimension=args.hashing_dim)


def _write_outputs(
    *,
    markdown: str,
    result: dict[str, Any],
    out: str | None,
    json_out: str | None,
) -> None:
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, encoding="utf-8")
    if json_out:
        path = Path(json_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def _validation_text(dataset: Any, validation: Any) -> str:
    lines = [
        f"数据集：{dataset.name} v{dataset.version}",
        f"数据集指纹：{dataset.dataset_sha256}",
        f"- 校验：{'通过' if validation.valid else '失败'}",
        f"- 段落数：{validation.paragraph_count}",
        f"- confirmed 标注：{validation.confirmed_label_count}",
        f"- candidate 标注：{validation.candidate_label_count}",
        f"- 未计分查询：{len(validation.unscored_query_ids)}",
    ]
    if validation.errors:
        lines.append("错误：")
        lines.extend(f"  - [{issue.code}] {issue.message}" for issue in validation.errors)
    if validation.warnings:
        lines.append("警告：")
        lines.extend(f"  - [{issue.code}] {issue.message}" for issue in validation.warnings)
    return "\n".join(lines)


def _run_dataset_evaluation(args: Any) -> int:
    from researchpilot.evaluation_data import (
        load_dataset,
        load_valid_dataset,
        validate_dataset,
    )
    from researchpilot.real_evaluation import render_real_markdown, run_real_evaluation

    if args.validate_only:
        dataset = load_dataset(args.dataset)
        validation = validate_dataset(dataset)
        if args.json:
            payload = validation.model_dump(mode="json")
            payload["dataset"] = {
                "name": dataset.name,
                "version": dataset.version,
                "fingerprint": dataset.dataset_sha256,
                "corpus_sha256": dataset.corpus_sha256,
                "queries_sha256": dataset.queries_sha256,
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(_validation_text(dataset, validation))
        return 0 if validation.valid else 2

    synthetic_names = {
        "retrieval_eval_bge.md",
        "retrieval_eval_bge.json",
        "retrieval_eval_hashing.md",
        "retrieval_eval_hashing.json",
    }
    if not args.force:
        for path_text in (args.out, args.json_out):
            if path_text and Path(path_text).name in synthetic_names:
                print(
                    "拒绝覆盖阶段四 B 的合成评估报告；请使用新的文件名，或显式加 --force。",
                    file=sys.stderr,
                )
                return 2

    dataset, validation = load_valid_dataset(args.dataset)
    top_k = args.top_k if args.top_k is not None else 5
    if top_k < 5:
        print("参数错误：真实语料评估至少需要 --top-k 5", file=sys.stderr)
        return 2
    candidate_k = args.candidate_k if args.candidate_k is not None else max(20, top_k)
    if candidate_k < top_k:
        print("参数错误：--candidate-k 不能小于 --top-k", file=sys.stderr)
        return 2

    embedding_kind = args.embedding or "bge"
    embedding = _build_embedding(embedding_kind, args)
    result = run_real_evaluation(
        dataset,
        embedding,
        top_k=top_k,
        candidate_k=candidate_k,
        rrf_k=args.rrf_k,
        validation=validation,
        paper_ids=args.paper_id,
        index_dir=args.index_dir,
        rebuild_index=args.rebuild_index,
    )
    markdown = render_real_markdown(result)

    _write_outputs(
        markdown=markdown,
        result=result,
        out=args.out,
        json_out=args.json_out,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(markdown)
    return 0


def _run_synthetic_evaluation(args: Any) -> int:
    if args.validate_only:
        print("参数错误：--validate-only 只能与 --dataset 一起使用", file=sys.stderr)
        return 2
    if args.paper_id:
        print("参数错误：--paper-id 只能与 --dataset 一起使用", file=sys.stderr)
        return 2
    embedding_kind = args.embedding or "hashing"
    embedding = _build_embedding(embedding_kind, args)
    top_k = args.top_k if args.top_k is not None else 3
    result = run_evaluation(
        embedding,
        top_k=top_k,
        rrf_k=args.rrf_k,
        candidate_k=args.candidate_k,
        index_dir=args.index_dir,
        rebuild_index=args.rebuild_index,
    )
    markdown = render_markdown(result)
    _write_outputs(
        markdown=markdown,
        result=result,
        out=args.out,
        json_out=args.json_out,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(markdown)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """命令行入口：``python -m researchpilot.evaluation``。"""
    import argparse

    from researchpilot.errors import EvaluationDataError, ResearchPilotError

    parser = argparse.ArgumentParser(
        prog="python -m researchpilot.evaluation",
        description=("检索评估：默认运行阶段四 B 合成回归；提供 --dataset 时运行真实论文评估。"),
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="真实评估数据目录（corpus.jsonl + queries.jsonl）或包含 papers/queries 的 JSON",
    )
    parser.add_argument(
        "--embedding",
        choices=["hashing", "bge"],
        default=None,
        help="hashing=确定性测试替身；bge=真实 BGE 模型（真实语料默认 bge）",
    )
    parser.add_argument("--model", default=None, help="BGE 模型名或本地模型目录")
    parser.add_argument("--device", default="cpu", help="BGE 设备：cpu 或 cuda")
    parser.add_argument("--hashing-dim", type=int, default=64, help="Hashing 后端维度")
    parser.add_argument("--paper-id", action="append", help="限定真实评估的论文 ID，可重复指定")
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="最终排名返回条数，真实评估默认 5 且不得小于 5",
    )
    parser.add_argument("--rrf-k", type=int, default=DEFAULT_RRF_K, help="RRF 常数（默认 60）")
    parser.add_argument("--candidate-k", type=int, default=None, help="混合检索每路候选池大小")
    parser.add_argument("--index-dir", help="可选的向量索引缓存根目录，按快照与模型隔离")
    parser.add_argument("--rebuild-index", action="store_true", help="重建当前快照和模型的向量索引")
    parser.add_argument("--out", default=None, help="Markdown 输出路径")
    parser.add_argument("--json-out", default=None, help="JSON 输出路径")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出到终端")
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="只加载并校验 --dataset，不运行检索评估",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="允许覆盖阶段四 B 的合成评估报告文件名",
    )
    args = parser.parse_args(argv)

    try:
        if args.dataset:
            return _run_dataset_evaluation(args)
        return _run_synthetic_evaluation(args)
    except EvaluationDataError as exc:
        print(f"数据错误：{exc}", file=sys.stderr)
        return 2
    except ResearchPilotError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"参数错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
