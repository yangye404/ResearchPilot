"""论文数据源。

保持与旧版 ``researchpilot.repositories`` 模块相同的公开名称，方便平滑迁移。
"""

from __future__ import annotations

from researchpilot.repositories.arxiv import (
    ARXIV_API_URL,
    ArxivRepository,
    build_arxiv_query,
    parse_atom,
)
from researchpilot.repositories.base import (
    BasePaperRepository,
    PaperRepository,
    SearchOutcome,
    SearchStatus,
)
from researchpilot.repositories.factory import SUPPORTED_SOURCES, build_repository
from researchpilot.repositories.mock import (
    MOCK_PAPERS,
    SIMULATED_DATA_NOTE,
    MockPaperRepository,
)

ARXIV_DATA_NOTE = (
    "论文元数据与摘要来自 arXiv API（export.arxiv.org）；"
    "全文是否下载和解析以本次 fulltext_status 与证据核验范围为准。"
)

#: 数据源 -> 报告中展示的来源说明。
DATA_SOURCE_NOTES: dict[str, str] = {
    "mock": SIMULATED_DATA_NOTE,
    "arxiv": ARXIV_DATA_NOTE,
}

__all__ = [
    "ARXIV_API_URL",
    "ARXIV_DATA_NOTE",
    "DATA_SOURCE_NOTES",
    "MOCK_PAPERS",
    "SIMULATED_DATA_NOTE",
    "SUPPORTED_SOURCES",
    "ArxivRepository",
    "BasePaperRepository",
    "MockPaperRepository",
    "PaperRepository",
    "SearchOutcome",
    "SearchStatus",
    "build_arxiv_query",
    "build_repository",
    "parse_atom",
]
