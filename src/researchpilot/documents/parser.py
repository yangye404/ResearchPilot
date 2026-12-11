"""PDF 文本解析与段落切分。

使用 PyMuPDF 提取每个页面的文本块（block），把短标题块识别为章节，
其余块作为段落。解析结果**不等同于原文排版**：只保证文本内容来自 PDF 本身。
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pymupdf

from researchpilot.schemas import FullTextDocument, PaperParagraph, SectionName

_WHITESPACE = re.compile(r"\s+")
_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")
_SECTION_PREFIX = re.compile(r"^(?:\d+|[IVXLC]+)\.?\s+", re.IGNORECASE)
_INLINE_ABSTRACT = re.compile(r"^abstract\s*[—–:-]\s*(.+)$", re.IGNORECASE)

#: 章节标题模式，按顺序匹配；未命中的标题保持 ``unknown``。
_SECTION_PATTERNS: tuple[tuple[re.Pattern[str], SectionName], ...] = (
    (re.compile(r"^(?:\d+\.?\s*)?abstract$", re.I), "abstract"),
    (re.compile(r"^(?:\d+\.?\s*)?introduction$", re.I), "introduction"),
    (
        re.compile(r"^(?:\d+\.?\s*)?(related work|background|literature review)$", re.I),
        "related_work",
    ),
    (
        re.compile(
            r"^(?:\d+\.?\s*)?(method|methods|methodology|approach|proposed method|"
            r"materials and methods|spatio-temporal cross networks?)$",
            re.I,
        ),
        "method",
    ),
    (
        re.compile(
            r"^(?:\d+\.?\s*)?(experiment|experiments|experimental setup|"
            r"evaluation|implementation details)$",
            re.I,
        ),
        "experiments",
    ),
    (re.compile(r"^(?:\d+\.?\s*)?results?$", re.I), "results"),
    (re.compile(r"^(?:\d+\.?\s*)?discussion$", re.I), "discussion"),
    (re.compile(r"^(?:\d+\.?\s*)?(conclusions?|concluding remarks)$", re.I), "conclusion"),
    (
        re.compile(r"^(?:\d+\.?\s*)?(references|bibliography|acknowledg\w*)$", re.I),
        "references",
    ),
)

_MAX_PARAGRAPH_CHARS = 1200
_MIN_PARAGRAPH_CHARS = 25
_MIN_DOCUMENT_CHARS = 50


def _normalize(text: str) -> str:
    return _WHITESPACE.sub(" ", text or "").strip()


def detect_section(text: str) -> SectionName | None:
    """把标题行映射到章节名；不是标题时返回 None。"""
    candidate = _normalize(text).rstrip(".:")
    candidate = _SECTION_PREFIX.sub("", candidate).strip()
    if not candidate:
        return None
    if _INLINE_ABSTRACT.match(candidate):
        return "abstract"
    if len(candidate) > 80:
        return None
    for pattern, section in _SECTION_PATTERNS:
        if pattern.match(candidate):
            return section
    return None


def _inline_section_text(text: str, section: SectionName) -> str:
    """取出与标题同行的正文，避免把 ``Abstract—...`` 整行丢弃。"""
    if section != "abstract":
        return ""
    match = _INLINE_ABSTRACT.match(_normalize(text))
    return match.group(1).strip() if match else ""


def _split_long_paragraph(text: str, limit: int = _MAX_PARAGRAPH_CHARS) -> list[str]:
    if len(text) <= limit:
        return [text]
    sentences = _SENTENCE_END.split(text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > limit:
            chunks.append(current.strip())
            current = sentence
        else:
            current = f"{current} {sentence}".strip() if current else sentence
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _page_lines(document: pymupdf.Document) -> list[list[str]]:
    """逐页取出文本行（保留换行，便于识别标题与段落边界）。"""
    pages: list[list[str]] = []
    for page in document:
        raw = page.get_text("text") or ""
        pages.append([_normalize(line) for line in raw.splitlines()])
    return pages


def _repeated_margins(pages: list[list[str]]) -> set[str]:
    """识别在多页重复出现的页眉/页脚文本。"""
    if len(pages) < 2:
        return set()
    counts: dict[str, int] = {}
    for lines in pages:
        non_empty = [line for line in lines if line]
        if not non_empty:
            continue
        for candidate in {non_empty[0], non_empty[-1]}:
            if len(candidate) <= 100:
                counts[candidate] = counts.get(candidate, 0) + 1
    threshold = max(2, int(len(pages) * 0.4))
    return {text for text, count in counts.items() if count >= threshold}


def _should_flush(buffer: list[str]) -> bool:
    """当前缓冲是否构成一个完整段落。"""
    text = " ".join(buffer)
    if len(text) >= _MAX_PARAGRAPH_CHARS:
        return True
    # 行尾是句末标点且已有足够内容时，视为段落边界。
    return len(text) >= 60 and bool(re.search(r"[.!?。！？]$", text))


def _emit_paragraphs(
    buffer: list[str],
    *,
    paper_id: str,
    page_number: int,
    section: SectionName,
    start_index: int,
) -> list[PaperParagraph]:
    """把当前缓冲转成段落；过短的片段直接丢弃。"""
    text = _normalize(" ".join(buffer))
    if len(text) < _MIN_PARAGRAPH_CHARS:
        return []
    return [
        PaperParagraph(
            paper_id=paper_id,
            paragraph_id=f"p{start_index + offset + 1:04d}",
            section=section,
            page_start=page_number,
            page_end=page_number,
            text=chunk,
            extraction_status="ok" if len(chunk) >= 40 else "partial",
        )
        for offset, chunk in enumerate(_split_long_paragraph(text))
    ]


def parse_pdf(
    path: str | Path,
    *,
    paper_id: str,
    title: str = "",
    source_url: str = "",
    pdf_url: str | None = None,
    from_cache: bool = False,
    byte_size: int | None = None,
) -> FullTextDocument:
    """解析 PDF 为带页码与章节的段落列表。

    解析失败不抛异常，而是返回 ``status=parse_failed`` 的文档，便于工作流降级。
    """
    base = {
        "paper_id": paper_id,
        "title": title,
        "source_url": source_url,
        "pdf_url": pdf_url,
        "local_path": str(path),
        "parser_version": getattr(pymupdf, "__version__", None),
        "from_cache": from_cache,
        "byte_size": byte_size,
    }

    try:
        pdf_bytes = Path(path).read_bytes()
        base["pdf_sha256"] = hashlib.sha256(pdf_bytes).hexdigest()
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return FullTextDocument(
            **base,
            status="parse_failed",
            message=f"无法打开 PDF：{type(exc).__name__}",
        )

    try:
        if document.is_encrypted:
            return FullTextDocument(**base, status="parse_failed", message="PDF 已加密，未尝试绕过")

        pages = _page_lines(document)
        page_count = document.page_count
    except Exception as exc:
        return FullTextDocument(
            **base,
            status="parse_failed",
            message=f"读取 PDF 失败：{type(exc).__name__}",
        )
    finally:
        document.close()

    total_chars = sum(len(" ".join(blocks)) for blocks in pages)
    if total_chars < _MIN_DOCUMENT_CHARS:
        return FullTextDocument(
            **base,
            status="empty_text",
            page_count=page_count,
            message="未提取到可用文本，可能是扫描版 PDF（本阶段不做 OCR）",
        )

    margins = _repeated_margins(pages)
    paragraphs: list[PaperParagraph] = []
    current_section: SectionName = "unknown"

    for page_number, lines in enumerate(pages, start=1):
        buffer: list[str] = []
        for line in lines:
            if not line:
                paragraphs.extend(
                    _emit_paragraphs(
                        buffer,
                        paper_id=paper_id,
                        page_number=page_number,
                        section=current_section,
                        start_index=len(paragraphs),
                    )
                )
                buffer = []
                continue
            if line in margins:
                continue
            section = detect_section(line)
            if section is not None:
                paragraphs.extend(
                    _emit_paragraphs(
                        buffer,
                        paper_id=paper_id,
                        page_number=page_number,
                        section=current_section,
                        start_index=len(paragraphs),
                    )
                )
                buffer = []
                current_section = section
                remainder = _inline_section_text(line, section)
                if remainder:
                    buffer.append(remainder)
                continue
            buffer.append(line)
            if _should_flush(buffer):
                paragraphs.extend(
                    _emit_paragraphs(
                        buffer,
                        paper_id=paper_id,
                        page_number=page_number,
                        section=current_section,
                        start_index=len(paragraphs),
                    )
                )
                buffer = []
        # 段落不跨页：页尾强制结束当前段落。
        paragraphs.extend(
            _emit_paragraphs(
                buffer,
                paper_id=paper_id,
                page_number=page_number,
                section=current_section,
                start_index=len(paragraphs),
            )
        )

    if not paragraphs:
        return FullTextDocument(
            **base,
            status="empty_text",
            page_count=page_count,
            message="未提取到可用段落，可能是扫描版 PDF（本阶段不做 OCR）",
        )

    # 单页 PDF 没有"重复出现"可用于识别页眉，这里丢弃开头的短标题行。
    first = paragraphs[0]
    if (
        first.section == "unknown"
        and len(first.text) < 80
        and not re.search(r"[.!?。！？]$", first.text)
    ):
        paragraphs.pop(0)
    for index, paragraph in enumerate(paragraphs, start=1):
        paragraph.paragraph_id = f"p{index:04d}"

    return FullTextDocument(
        **base,
        status="parsed",
        page_count=page_count,
        paragraphs=paragraphs,
    )
