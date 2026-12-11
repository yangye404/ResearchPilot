"""Find passages where authors introduce or describe their own method."""

from __future__ import annotations

import re
from collections.abc import Sequence

from researchpilot.retrieval import tokenize
from researchpilot.schemas import PaperParagraph

_METHOD = r"(?:methods?|approach(?:es)?|frameworks?|models?|architectures?|algorithms?|networks?)"
_INTRODUCE = r"(?:propos(?:e[sd]?|ing)|introduc(?:e[sd]?|ing)|present(?:s|ed)?|develop(?:s|ed)?)"
_METHOD_QUERY = re.compile(
    rf"\b(?:(?:core|main|proposed|novel)\s+{_METHOD}"
    rf"|{_METHOD}\s+(?:(?:is|are|was|were)\s+)?(?:proposed|introduced|presented)"
    rf"|{_METHOD}\s+(?:did|does|do)\s+(?:the\s+)?(?:authors?|paper|study)\s+{_INTRODUCE})\b"
    r"|(?:核心|主要)(?:研究)?(?:方法|模型|算法|框架|架构)|(?:提出|采用)了?(?:什么|哪种)(?:方法|模型|算法|框架)",
    re.IGNORECASE,
)
_AUTHOR_METHOD = re.compile(
    rf"\b(?:(?:we|this (?:paper|work|study))\s+{_INTRODUCE}\b[^.!?]{{0,100}}\b{_METHOD}"
    rf"|(?:our|the proposed)\s+(?:[\w-]+\s+){{0,4}}{_METHOD}\s+"
    r"(?:is\s+(?:an?|based|built|composed)|consists|comprises|combines|integrates|uses)"
    rf"|(?:novel|new)\s+[^.!?]{{0,100}}\b{_METHOD}(?:\s*\([^()\n]{{1,30}}\))?\s+"
    r"(?:is|was)\s+proposed)\b"
    r"|(?:本文|本研究|我们)(?:提出|设计|引入)[^。！？]{0,45}(?:方法|模型|算法|网络|框架)",
    re.IGNORECASE,
)
_OVERVIEW_SECTIONS = frozenset({"abstract", "introduction", "method", "conclusion", "unknown"})
_OUTLINE = re.compile(
    r"\b(?:the rest of (?:this|the) paper|first(?:ly)?[.,]\s*second(?:ly)?)\b", re.IGNORECASE
)


def find_method_overviews(paragraphs: Sequence[PaperParagraph]) -> tuple[PaperParagraph, ...]:
    return tuple(
        paragraph
        for paragraph in paragraphs
        if paragraph.section in _OVERVIEW_SECTIONS
        and _AUTHOR_METHOD.search(paragraph.text)
        and not _OUTLINE.search(paragraph.text)
    )


def include_method_overviews(
    query: str,
    ranking: list[PaperParagraph],
    overviews: Sequence[PaperParagraph],
    *,
    top_k: int,
    paper_ids: list[str] | None,
    sections: list[str] | None,
) -> list[PaperParagraph]:
    """Reserve up to two positions for author descriptions on method questions."""
    if top_k <= 0 or not overviews or not _METHOD_QUERY.search(query or ""):
        return ranking

    allowed_papers, allowed_sections = set(paper_ids or ()), set(sections or ())
    eligible = [
        paragraph
        for paragraph in overviews
        if (not allowed_papers or paragraph.paper_id in allowed_papers)
        and (not allowed_sections or paragraph.section in allowed_sections)
    ]
    terms = tokenize(query)
    paper_rank = {
        paper_id: index
        for index, paper_id in enumerate(dict.fromkeys(item.paper_id for item in ranking))
    }
    eligible.sort(
        key=lambda paragraph: (
            -len(terms & tokenize(paragraph.text)),
            paper_rank.get(paragraph.paper_id, len(paper_rank)),
            paragraph.paper_id,
            paragraph.paragraph_id,
        )
    )
    combined = list(ranking)
    for slot, paragraph in zip((0, 2), eligible, strict=False):
        if slot >= top_k:
            break
        existing = next(
            (
                index
                for index, item in enumerate(combined)
                if item.paper_id == paragraph.paper_id
                and item.paragraph_id == paragraph.paragraph_id
            ),
            None,
        )
        if existing is not None:
            if existing <= slot:
                continue
            combined.pop(existing)
        combined.insert(slot, paragraph)
    return combined[:top_k]
