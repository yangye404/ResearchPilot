"""证据引用构造与原文一致性校验。"""

from __future__ import annotations

import re

from researchpilot.schemas import EvidenceRef, FullTextDocument, PaperParagraph

_WHITESPACE = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\.\.\.|…")


def normalize_whitespace(text: str) -> str:
    return _WHITESPACE.sub(" ", text or "").strip()


def quote_matches(quote: str | None, paragraph_text: str) -> bool:
    """判断摘录是否真的来自段落文本。

    允许用 ``...`` 省略中间部分，但每一段摘录都必须按顺序出现在原文中。
    """
    normalized_quote = normalize_whitespace(quote or "")
    if not normalized_quote:
        return False
    source = normalize_whitespace(paragraph_text)
    if normalized_quote in source:
        return True
    fragments = [part.strip() for part in _ELLIPSIS.split(normalized_quote)]
    fragments = [part for part in fragments if part]
    if len(fragments) <= 1:
        return False
    cursor = 0
    for fragment in fragments:
        index = source.find(fragment, cursor)
        if index < 0:
            return False
        cursor = index + len(fragment)
    return True


def build_evidence_ref(
    document: FullTextDocument, paragraph: PaperParagraph, *, quote_chars: int = 300
) -> EvidenceRef:
    """用真实段落文本构造证据引用；``quote`` 是段落的逐字前缀。"""
    return EvidenceRef(
        paper_id=paragraph.paper_id,
        source_type="fulltext",
        paragraph_id=paragraph.paragraph_id,
        section=paragraph.section,
        page_start=paragraph.page_start,
        page_end=paragraph.page_end,
        quote=paragraph.text[:quote_chars],
        title=document.title or None,
        paper_url=document.source_url or None,
        pdf_url=document.pdf_url,
    )
