"""Find the two evidence types needed for dataset-and-metric questions."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

from researchpilot.result_table_retrieval import ResultTable
from researchpilot.schemas import PaperParagraph

_DATA_QUERY = re.compile(r"\b(?:data[ -]?sets?|benchmarks?|test sets?)\b|数据集|测试集", re.I)
_METRIC_QUERY = re.compile(
    r"\b(?:metrics?|evaluation criteria|performance measures?)\b|(?:评价|评估|评测|性能)指标",
    re.I,
)
_DATASET_TITLE = re.compile(
    r"^(?:\d+\s+)?(?:[a-z0-9][.)]\s+)?(?:[\w-]+\s+){0,4}"
    r"(?:data[ -]?sets?|benchmarks?|data collection)\b"
    r"|^table\s+(?:\d+[a-z]?|[ivxlcdm]+)[.:]\s*(?:statistics of\s+)?datasets?\b"
    r"|^(?:\d+[.、]?\s*)?(?:实验)?数据集",
    re.I,
)
_DATASET_USE = re.compile(
    r"\b(?:evaluat\w*|test\w*|train\w*|benchmark\w*|forecasting)\b[^.!?]{0,100}\b(?:on|using|with)\b"
    r"[^.!?]{0,90}\b(?:data[ -]?sets?|benchmarks?|corpus|corpora)\b"
    r"|(?:在|使用)[^。！？]{0,45}数据集[^。！？]{0,25}(?:评估|训练|测试)",
    re.I,
)
_METRIC = (
    r"\b(?:accuracy|top[- ][15]|f[- ]?(?:1|scores?|measures?)|precision|recall|auc|map|iou|"
    r"bleu|rouge|mae|mse|rmse|mrr|ndcg|spearman|flops|latency|throughput)\b"
    r"|准确率|精确率|召回率|延迟|吞吐量"
)
_METRIC_NAME = re.compile(_METRIC, re.I)
_METRIC_STATEMENT = re.compile(
    rf"\b(?:report|calculate|measure|compute)\s+(?:the\s+)?(?:{_METRIC})"
    rf"|\bmetrics?\s*(?:(?:is|are|include)\s+|:\s*)?(?:{_METRIC})"
    rf"|(?:{_METRIC})(?:@\d+k?)?[^.!?]{{0,90}}\b(?:as (?:the |main )?metrics?|are reported)\b"
    rf"|(?:采用|报告|计算)(?:{_METRIC})",
    re.I,
)
_METRIC_TABLE_HEADER = re.compile(
    rf"\bmetrics?\s+(?:{_METRIC})|\btop[- ][15]\s*(?:\(%\)|acc(?:uracy)?\b)"
    r"|\b(?:mrr|ndcg|recall)@\d+",
    re.I,
)
_DECIMAL_VALUE = re.compile(r"(?<![\w.])(?:\d+\.\d+|\.\d+)(?!\d|\.\d)")
_TABLE_CAPTION = re.compile(r"\btable\s+(?:\d+[a-z]?|[ivxlcdm]+)\s*:", re.I)
_SETUP_SECTIONS = frozenset({"unknown", "method", "experiments", "results"})


@dataclass(frozen=True, slots=True)
class EvaluationSetupEvidence:
    datasets: tuple[PaperParagraph, ...] = ()
    metrics: tuple[PaperParagraph, ...] = ()


def find_evaluation_setup(
    paragraphs: Sequence[PaperParagraph], tables: Sequence[ResultTable]
) -> EvaluationSetupEvidence:
    """Prefer dataset descriptions and captions that explicitly name a metric."""
    dataset_headings, dataset_uses, metric_statements, metric_rows = [], [], [], []
    for paragraph in paragraphs:
        if paragraph.section not in _SETUP_SECTIONS:
            continue
        text = unicodedata.normalize("NFKC", paragraph.text).strip()
        if _DATASET_TITLE.search(text):
            dataset_headings.append(paragraph)
        elif _DATASET_USE.search(text):
            dataset_uses.append(paragraph)
        if _METRIC_STATEMENT.search(text):
            metric_statements.append(paragraph)
        elif _METRIC_TABLE_HEADER.search(text) and (
            _TABLE_CAPTION.search(text) or len(_DECIMAL_VALUE.findall(text)) >= 4
        ):
            metric_rows.append(paragraph)
    metric_headings = [table.heading for table in tables if _METRIC_NAME.search(table.caption)]
    return EvaluationSetupEvidence(
        datasets=tuple(dataset_headings + dataset_uses),
        metrics=tuple(metric_headings + metric_statements + metric_rows),
    )


def _key(paragraph: PaperParagraph) -> tuple[str, str]:
    return paragraph.paper_id, paragraph.paragraph_id


def include_evaluation_setup(
    query: str,
    ranking: list[PaperParagraph],
    evidence: EvaluationSetupEvidence,
    *,
    top_k: int,
    paper_ids: list[str] | None,
    sections: list[str] | None,
) -> list[PaperParagraph]:
    """Supply missing dataset or metric evidence without replacing present evidence."""
    if top_k <= 0 or not (_DATA_QUERY.search(query or "") and _METRIC_QUERY.search(query or "")):
        return ranking
    allowed_papers, allowed_sections = set(paper_ids or ()), set(sections or ())
    protected: set[tuple[str, str]] = set()
    missing: dict[tuple[str, str], PaperParagraph] = {}
    priority = {
        paper_id: index
        for index, paper_id in enumerate(dict.fromkeys(paragraph.paper_id for paragraph in ranking))
    }
    missing_metric_only = False
    for kind, options in (("dataset", evidence.datasets), ("metric", evidence.metrics)):
        eligible = [
            paragraph
            for paragraph in options
            if (not allowed_papers or paragraph.paper_id in allowed_papers)
            and (not allowed_sections or paragraph.section in allowed_sections)
        ]
        eligible_keys = {_key(paragraph) for paragraph in eligible}
        matches = {_key(p) for p in ranking if _key(p) in eligible_keys}
        if matches:
            protected.update(matches)
        elif eligible:
            candidate = min(eligible, key=lambda p: priority.get(p.paper_id, len(priority)))
            missing[_key(candidate)] = candidate
            missing_metric_only = kind == "metric" and bool(protected)

    # Reserve slots for the original evidence, including matches at the cutoff.
    additions = list(missing.values())[: max(0, top_k - len(protected))]
    if not additions:
        return ranking
    if missing_metric_only:
        if len(ranking) < top_k:
            return ranking + additions
        # Fill the last uncovered slot so even an unrecognized early hit keeps its rank.
        for slot in range(top_k - 1, 0, -1):
            if _key(ranking[slot]) not in protected:
                return ranking[:slot] + additions + ranking[slot + 1 :]
        return ranking

    uncovered = iter(additions + [p for p in ranking if _key(p) not in protected])
    return [
        ranking[slot]
        if slot < len(ranking) and _key(ranking[slot]) in protected
        else next(uncovered)
        for slot in range(min(top_k, len(ranking) + len(additions)))
    ]
