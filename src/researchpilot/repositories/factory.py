"""数据源工厂：把配置里的名字映射成具体 repository。"""

from __future__ import annotations

import httpx

from researchpilot.repositories.arxiv import ARXIV_API_URL, ArxivRepository
from researchpilot.repositories.base import PaperRepository
from researchpilot.repositories.mock import MockPaperRepository

SUPPORTED_SOURCES = ("mock", "arxiv")


def build_repository(
    source: str,
    *,
    arxiv_base_url: str = ARXIV_API_URL,
    arxiv_timeout_s: float = 30.0,
    arxiv_max_retries: int = 2,
    arxiv_min_interval_s: float = 3.0,
    arxiv_max_results_cap: int = 20,
    client: httpx.Client | None = None,
) -> PaperRepository:
    """按名字构建数据源；未知名字直接报错，不回落到 mock。"""
    key = (source or "mock").strip().lower()
    if key == "mock":
        return MockPaperRepository()
    if key == "arxiv":
        return ArxivRepository(
            base_url=arxiv_base_url,
            timeout_s=arxiv_timeout_s,
            max_retries=arxiv_max_retries,
            min_interval_s=arxiv_min_interval_s,
            max_results_cap=arxiv_max_results_cap,
            client=client,
        )
    raise ValueError(f"未知论文数据源 {source!r}，可选：{', '.join(SUPPORTED_SOURCES)}")
