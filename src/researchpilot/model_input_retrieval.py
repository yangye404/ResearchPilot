"""Find descriptions of what a model consumes and how its input is prepared."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from researchpilot.schemas import PaperParagraph

_INPUT_QUERY = re.compile(
    r"\b(?:(?:what|which)\s+(?:(?:kinds?|types?)\s+of\s+)?inputs?"
    r"|(?:model|network|system)\s+inputs?"
    r"|(?:what|which)\s+(?:data|signals?|features?|modalities)\s+(?:does|do|did)\s+(?:the\s+)?"
    r"(?:model|network|system)\s+(?:use|consume|accept|receive))\b"
    r"|(?:模型|网络)(?:的)?输入|输入(?:信息|数据|模态|是什么|有哪些)",
    re.IGNORECASE,
)
_DATA = (
    r"(?:frames?|videos?|images?|tokens?|texts?|audio|waveforms?|signals?|"
    r"features?|vectors?|sequences?|embeddings?|histories|measurements?|point clouds?|"
    r"time series|patches)"
)
_BRANCH = r"(?:models?|networks?|branches?|paths?|pathways?|encoders?|decoders?|backbones?)"
_ROUTED_INPUT = re.compile(
    rf"\b{_DATA}\b[^.!?]{{0,90}}\b(?:processed by|fed (?:to|into|through)|enter(?:s)?)\b"
    rf"[^.!?]{{0,65}}\b{_BRANCH}\b",
    re.IGNORECASE,
)
_INPUT_OBJECT = re.compile(
    rf"(?<!\bnumber of )(?<!\bcount of )\binputs?\s+(?:[\w-]+\s+){{0,3}}{_DATA}\b",
    re.IGNORECASE,
)
_INPUT_DECLARATION = re.compile(
    rf"\binputs?\s*(?:[:=]\s*|(?:are|include|consist of)\s+)(?:[\w-]+\s+){{0,3}}{_DATA}\b"
    rf"|\b{_DATA}\s+(?:are |is )?(?:used|provided|passed|serves?)\s+as\s+"
    r"(?:(?:the|model|transformer)\s+){0,2}inputs?\b"
    rf"|\b{_DATA}\s+(?:are|is|form)\s+(?:the\s+)?(?:[\w-]+\s+){{0,3}}inputs?\b"
    rf"|\b{_BRANCH}\s+(?:accepts?|receives?|consumes?|takes?)\b[^.!?]{{0,75}}\b{_DATA}\b"
    rf"|\binput tokens?\s+(?:only\s+)?(?:contains?|represents?)\s+[^.!?]{{0,45}}"
    rf"\b(?:channels?|{_DATA})\b"
    r"|(?:以|将)[^。！？]{1,30}(?:作为|输入至)(?:模型|网络)?输入",
    re.IGNORECASE,
)
_PREPARATION = re.compile(
    r"\b(?:sample[ds]?|split (?:to|into)|(?:decomposed|divided|segmented) into"
    r"|divide\b[^.!?]+?\binto"
    r"|normaliz\w*|tokeniz\w*|subtract\w*|stack\w*|crop\w*|converted (?:to|into)"
    r"|(?:add|adding|prepend|prepending)\s+[^.!?]{0,40}\bprefix)\b"
    r"|采样|归一化|分词|差分|切分",
    re.IGNORECASE,
)
_INPUT_SECTIONS = frozenset({"abstract", "introduction", "method", "experiments", "unknown"})
_OWN_METHOD = re.compile(
    r"\b(?:our (?:model|architecture|method|approach|proposal|work)"
    r"|we (?:propose|introduce|use|adopt))\b",
    re.I,
)
_OTHER_WORK = re.compile(
    r"\b(?:their (?:paper|model|method)|the authors (?:propose|report))\b", re.I
)
_TABLE_CAPTION = re.compile(r"^(?:table\s+(?:\d+[a-z]?|[ivxlcdm]+)\b|表\s*\d+)", re.I)
_FIGURE_CAPTION = re.compile(r"^(?:fig(?:ure)?\.?\s+\d+\b|图\s*\d+)\s*[.:–—-]?\s*", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")


def find_input_descriptions(paragraphs: Sequence[PaperParagraph]) -> tuple[PaperParagraph, ...]:
    """Prefer explicit input routing and preparation, with captions as a fallback."""
    routed, prepared, declared, captions = [], [], [], []
    for paragraph in paragraphs:
        text = unicodedata.normalize("NFKC", paragraph.text).strip()
        own_method = _OWN_METHOD.search(text)
        if paragraph.section not in _INPUT_SECTIONS and not (
            paragraph.section == "related_work" and own_method
        ):
            continue
        if _TABLE_CAPTION.match(text) or (_OTHER_WORK.search(text) and not own_method):
            continue
        if _ROUTED_INPUT.search(text):
            routed.append(paragraph)
            continue
        explicit = _INPUT_DECLARATION.search(text)
        if caption := _FIGURE_CAPTION.match(text):
            if explicit or _INPUT_OBJECT.match(text, caption.end()):
                captions.append(paragraph)
        elif any(
            _PREPARATION.search(sentence) and _INPUT_OBJECT.search(sentence)
            for sentence in _SENTENCE_END.split(text)
        ):
            prepared.append(paragraph)
        elif explicit:
            declared.append(paragraph)
    return tuple(routed + prepared + declared + captions)


def include_model_inputs(
    query: str,
    ranking: list[PaperParagraph],
    descriptions: Sequence[PaperParagraph],
    *,
    top_k: int,
    paper_ids: list[str] | None,
    sections: list[str] | None,
) -> list[PaperParagraph]:
    """Add direct input evidence only when the original ranking lacks it."""
    if top_k <= 0 or not descriptions or not _INPUT_QUERY.search(query or ""):
        return ranking
    allowed_papers, allowed_sections = set(paper_ids or ()), set(sections or ())
    eligible = [
        paragraph
        for paragraph in descriptions
        if (not allowed_papers or paragraph.paper_id in allowed_papers)
        and (not allowed_sections or paragraph.section in allowed_sections)
    ]
    if not eligible:
        return ranking
    ranked_keys = {(p.paper_id, p.paragraph_id) for p in ranking}
    if any((p.paper_id, p.paragraph_id) in ranked_keys for p in eligible):
        return ranking
    paper_priority = {
        paper_id: index for index, paper_id in enumerate(dict.fromkeys(p.paper_id for p in ranking))
    }
    if paper_priority:
        eligible.sort(key=lambda p: paper_priority.get(p.paper_id, len(paper_priority)))
    return [*eligible[:2], *ranking][:top_k]
