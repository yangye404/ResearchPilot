"""工作流级配置（构造参数，不进入 .env 体系）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True, slots=True)
class WorkflowConfig:
    """一次研究工作流的资源与重试上限。

    这些值属于**工作流构造参数**，与模型供应商配置分开：
    模型配置描述"用哪个模型"，这里描述"允许跑多久、跑多少步"。
    """

    max_retries: int = 1
    max_model_calls: int = 24
    max_tool_calls: int = 8
    max_seconds: float = 120.0
    max_papers: int = 8
    concurrency: int = 3
    fulltext_paragraphs: int = 10
    retrieval: str = "keyword"
    rrf_k: int = 60
    retrieval_candidate_k: int = 20
    now_year: int = 0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries 不能为负数")
        if self.max_model_calls < 1:
            raise ValueError("max_model_calls 必须大于 0")
        if not math.isfinite(self.max_seconds) or self.max_seconds <= 0:
            raise ValueError("max_seconds 必须是大于 0 的有限数值")
        if self.max_papers < 1:
            raise ValueError("max_papers 必须大于 0")
        if self.concurrency < 1:
            raise ValueError("concurrency 必须大于 0")
        if self.fulltext_paragraphs < 0:
            raise ValueError("fulltext_paragraphs 不能为负数")
        if self.retrieval not in {"keyword", "vector", "bm25", "hybrid"}:
            raise ValueError("retrieval 只能是 keyword、vector、bm25 或 hybrid")
        if self.rrf_k < 0:
            raise ValueError("rrf_k 不能为负数")
        if self.retrieval_candidate_k < 1:
            raise ValueError("retrieval_candidate_k 必须大于 0")
        if self.now_year == 0:
            object.__setattr__(self, "now_year", datetime.now().year)
