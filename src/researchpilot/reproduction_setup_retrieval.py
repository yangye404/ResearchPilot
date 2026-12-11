"""Retrieve the reported settings needed to check reproducibility gaps."""

from __future__ import annotations

import re
from collections.abc import Sequence

from researchpilot.schemas import PaperParagraph

_REPRODUCTION_TOPIC = re.compile(
    r"\b(?:reproduc\w*|replicat\w*|implementation details?|experimental (?:setup|conditions?))\b"
    r"|复现|可重复性|实现细节|实验(?:设置|条件)",
    re.I,
)
_GAP_QUERY = re.compile(
    r"\b(?:undisclosed|unreported|unspecified|undocumented|omitted|missing|gaps?"
    r"|not (?:disclosed|reported|specified|documented|provided|given))\b"
    r"|未(?:公开|披露|说明|报告|提供|给出)|缺(?:少|失|口)",
    re.I,
)
_TRAINING_PARAMETER = re.compile(
    r"\b(batch size|learning rate|weight decay|momentum|epochs?|random seed)\b"
    r"\s*(?:[:=]|of\b|is\b|was\b|set to\b)?\s*\d",
    re.I,
)
_HARDWARE = re.compile(r"\b(?:cpus?|gpus?|tpus?)\b", re.I)
_SOFTWARE = re.compile(
    r"\b(?:pytorch|tensorflow|jax|cuda|cudnn|scikit-learn|software (?:stack|version))\b", re.I
)
_SETUP_SECTIONS = frozenset({"method", "experiments", "results", "unknown"})


def find_reproduction_settings(paragraphs: Sequence[PaperParagraph]) -> tuple[PaperParagraph, ...]:
    """Prefer concrete training settings, then hardware and software descriptions."""
    training, environment = [], []
    for paragraph in paragraphs:
        if paragraph.section not in _SETUP_SECTIONS:
            continue
        settings = {name.lower() for name in _TRAINING_PARAMETER.findall(paragraph.text)}
        if len(settings) >= 2:
            training.append(paragraph)
        elif _HARDWARE.search(paragraph.text) and _SOFTWARE.search(paragraph.text):
            environment.append(paragraph)
    return tuple(training + environment)


def include_reproduction_settings(
    query: str,
    ranking: list[PaperParagraph],
    settings: Sequence[PaperParagraph],
    *,
    top_k: int,
    paper_ids: list[str] | None,
    sections: list[str] | None,
) -> list[PaperParagraph]:
    """Fill an early evidence gap while keeping the original body candidates in order."""
    if (
        top_k <= 0
        or not settings
        or not (_REPRODUCTION_TOPIC.search(query) and _GAP_QUERY.search(query))
    ):
        return ranking

    allowed_papers, allowed_sections = set(paper_ids or ()), set(sections or ())
    eligible = [
        p
        for p in settings
        if (not allowed_papers or p.paper_id in allowed_papers)
        and (not allowed_sections or p.section in allowed_sections)
    ]
    eligible_keys = {(p.paper_id, p.paragraph_id) for p in eligible}
    if not eligible or any((p.paper_id, p.paragraph_id) in eligible_keys for p in ranking[:3]):
        return ranking

    paper_priority = {
        paper_id: rank for rank, paper_id in enumerate(dict.fromkeys(p.paper_id for p in ranking))
    }
    eligible.sort(key=lambda p: paper_priority.get(p.paper_id, len(paper_priority)))
    promoted = eligible[:2]
    promoted_keys = {(p.paper_id, p.paragraph_id) for p in promoted}
    tail = [p for p in ranking if (p.paper_id, p.paragraph_id) not in promoted_keys]
    tail.sort(key=lambda p: p.section == "references")
    return (promoted + tail)[:top_k]
