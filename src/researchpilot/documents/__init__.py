"""PDF 全文获取、解析与证据定位。"""

from __future__ import annotations

from researchpilot.documents.evidence import (
    build_evidence_ref,
    normalize_whitespace,
    quote_matches,
)
from researchpilot.documents.fetcher import FetchResult, PdfFetcher, PdfFetchError
from researchpilot.documents.parser import parse_pdf
from researchpilot.documents.service import FullTextService

__all__ = [
    "FetchResult",
    "FullTextService",
    "PdfFetchError",
    "PdfFetcher",
    "build_evidence_ref",
    "normalize_whitespace",
    "parse_pdf",
    "quote_matches",
]
