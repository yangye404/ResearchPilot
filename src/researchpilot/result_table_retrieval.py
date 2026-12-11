"""Retrieve quantitative evidence from result tables split into caption and body."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import zip_longest

from researchpilot.retrieval import tokenize
from researchpilot.schemas import PaperParagraph

_RESULT_QUERY = re.compile(
    r"\b(?:(?:experimental|quantitative|benchmark|evaluation|ablation|empirical)"
    r"\s+(?:results?|outcomes?|scores?)|(?:results?|scores?)\s+(?:(?:are|were)\s+)?reported"
    r"|(?:reported|achieved)\s+(?:results?|scores?|performance)|how\s+well\s+(?:did|does|do))\b"
    r"|(?:实验|评测|评估|量化|消融|对比|基准|测试)(?:的)?(?:结果|成绩)|(?:表现|效果)如何",
    re.IGNORECASE,
)
_TABLE_HEADING = re.compile(r"^table\s+(?:\d+[a-z]?|[ivxlcdm]+)\b[\s.:–—-]*", re.IGNORECASE)
_RESULT_CAPTION = re.compile(
    r"\b(?:results?|comparisons?|benchmark|performance|ablations?|accuracy|f[- ]?scores?"
    r"|f1|recall|precision|auc|latency|throughput|flops)\b|实验结果|对比|准确率|消融|性能|吞吐",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\w.])(?:\d+(?:\.\d+)?|\.\d+)(?![\d.])")
_RESULT_SECTIONS = frozenset({"unknown", "experiments", "results", "discussion"})


def _normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip()


@dataclass(frozen=True, slots=True)
class ResultTable:
    caption: str
    heading: PaperParagraph
    body: PaperParagraph


def find_result_tables(paragraphs: Sequence[PaperParagraph]) -> tuple[ResultTable, ...]:
    """Keep the numeric paragraph of each recognizable experimental table."""
    tables = []
    for index, paragraph in enumerate(paragraphs):
        if paragraph.section not in _RESULT_SECTIONS:
            continue
        text = _normalized(paragraph.text)
        heading = _TABLE_HEADING.match(text)
        if heading is None:
            continue
        caption = text[heading.end() :].partition(".")[0]
        if not _RESULT_CAPTION.search(caption):
            continue
        if len(_NUMBER.findall(text[heading.end() :])) >= 4:
            tables.append(ResultTable(caption, paragraph, paragraph))
        elif index + 1 < len(paragraphs):
            following = paragraphs[index + 1]
            if (
                following.paper_id == paragraph.paper_id
                and following.section == paragraph.section
                and paragraph.page_end <= following.page_start <= paragraph.page_end + 1
            ):
                body = _normalized(following.text)
                if not _TABLE_HEADING.match(body) and len(_NUMBER.findall(body)) >= 4:
                    tables.append(ResultTable(caption, paragraph, following))
    return tuple(tables)


def include_result_tables(
    query: str,
    ranking: list[PaperParagraph],
    tables: Sequence[ResultTable],
    *,
    top_k: int,
    paper_ids: list[str] | None,
    sections: list[str] | None,
) -> list[PaperParagraph]:
    """For outcome questions, interleave table bodies and ordinary ranked evidence."""
    if top_k <= 0 or not tables or not _RESULT_QUERY.search(_normalized(query or "")):
        return ranking
    allowed_papers, allowed_sections = set(paper_ids or ()), set(sections or ())
    eligible = [
        table
        for table in tables
        if (not allowed_papers or table.body.paper_id in allowed_papers)
        and (not allowed_sections or table.body.section in allowed_sections)
    ]
    if not eligible:
        return ranking

    terms = tokenize(query)
    paper_rank = {
        paper_id: index
        for index, paper_id in enumerate(dict.fromkeys(item.paper_id for item in ranking))
    }
    eligible.sort(
        key=lambda table: (
            -len(terms & tokenize(table.caption + " " + table.body.text)),
            paper_rank.get(table.body.paper_id, len(paper_rank)),
            table.body.paper_id,
            table.body.page_start,
            table.body.paragraph_id,
        )
    )
    promoted = {(table.body.paper_id, table.body.paragraph_id) for table in eligible}
    ordinary = (p for p in ranking if (p.paper_id, p.paragraph_id) not in promoted)
    combined = []
    for table, paragraph in zip_longest(eligible, ordinary):
        if table is not None:
            combined.append(table.body)
        if paragraph is not None:
            combined.append(paragraph)
        if len(combined) >= top_k:
            break
    return combined[:top_k]
