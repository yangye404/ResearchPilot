"""本地模拟论文数据源。

仅用于离线演示与测试：所有 ``source_url`` 指向不可解析的 ``example.invalid``，
``is_simulated`` 恒为 True，绝不会伪装成真实文献。
"""

from __future__ import annotations

from collections.abc import Sequence

from researchpilot.repositories.base import BasePaperRepository, SearchOutcome
from researchpilot.retrieval import rank_papers
from researchpilot.schemas import Paper

#: 模拟论文数据集（非真实发表文献）。
MOCK_PAPERS: tuple[Paper, ...] = (
    Paper(
        paper_id="mock-smoke-2024-01",
        title="Deep Learning for Early Smoke Detection in Surveillance Video",
        authors=["Li Wei", "Chen Yu", "Zhang Hao"],
        year=2024,
        abstract=(
            "Early smoke detection is critical for fire safety. We propose a lightweight "
            "spatiotemporal network that combines a MobileNetV3 backbone with a temporal "
            "attention module. On the public SmokeBench dataset, the method reports "
            "94.2% accuracy and 12 FPS on a single RTX 3060 GPU. Training takes about "
            "6 hours. The main limitation is sensitivity to night-time illumination."
        ),
        keywords=["smoke detection", "deep learning", "video", "fire safety"],
        source_url="https://example.invalid/mock-papers/mock-smoke-2024-01",
        doi="10.0000/mock.2024.01",
        code_url="https://example.invalid/mock-code/mock-smoke-2024-01",
    ),
    Paper(
        paper_id="mock-smoke-2025-02",
        title="轻量化深度学习烟雾检测方法研究",
        authors=["王明", "李静"],
        year=2025,
        abstract=(
            "针对现有烟雾检测模型参数量大的问题，本文提出一种轻量化卷积网络。"
            "我们在自建烟雾数据集上进行实验，模型参数量减少约 40%。"
            "摘要未给出具体精度数值，也未说明训练所使用的硬件配置。"
        ),
        keywords=["烟雾检测", "轻量化", "深度学习"],
        source_url="https://example.invalid/mock-papers/mock-smoke-2025-02",
        doi=None,
        code_url=None,
    ),
    Paper(
        paper_id="mock-smoke-2023-03",
        title="Smoke Segmentation with U-Net Variants",
        authors=["A. Novak", "M. Rossi"],
        year=2023,
        abstract=(
            "We compare three U-Net variants for smoke segmentation. Experiments use a "
            "private dataset and report mean IoU of 0.78 for the best variant. "
            "No source code is released."
        ),
        keywords=["smoke", "segmentation", "u-net"],
        source_url="https://example.invalid/mock-papers/mock-smoke-2023-03",
        doi="10.0000/mock.2023.03",
        code_url=None,
    ),
    Paper(
        paper_id="mock-smoke-2019-04",
        title="Classical Texture Features for Smoke Recognition",
        authors=["P. Duarte"],
        year=2019,
        abstract=(
            "This early work applies hand-crafted texture descriptors to smoke recognition. "
            "It predates the deep learning wave and is included only for historical context."
        ),
        keywords=["smoke", "texture", "classical features"],
        source_url="https://example.invalid/mock-papers/mock-smoke-2019-04",
        doi=None,
        code_url="https://example.invalid/mock-code/mock-smoke-2019-04",
    ),
    Paper(
        paper_id="mock-vision-2024-05",
        title="A Survey of Video Understanding Benchmarks",
        authors=["S. Iyer"],
        year=2024,
        abstract=(
            "We survey video understanding benchmarks and discuss evaluation protocols. "
            "The survey focuses on action recognition and reports no new method."
        ),
        keywords=["video understanding", "benchmark", "survey"],
        source_url="https://example.invalid/mock-papers/mock-vision-2024-05",
        doi=None,
        code_url=None,
    ),
    Paper(
        paper_id="mock-protein-2024-06",
        title="Protein Folding with Equivariant Networks",
        authors=["R. Gupta"],
        year=2024,
        abstract=(
            "We study protein structure prediction with equivariant graph networks. "
            "This paper is unrelated to fire-safety vision tasks and serves as a "
            "negative control."
        ),
        keywords=["protein", "graph neural network", "structure prediction"],
        source_url="https://example.invalid/mock-papers/mock-protein-2024-06",
        doi=None,
        code_url=None,
    ),
    Paper(
        paper_id="mock-smoke-2026-07",
        title="Transformer-Based Smoke Detection with Limited Annotations",
        authors=["H. Tanaka", "Y. Sato"],
        year=2026,
        abstract=(
            "We study smoke detection under limited annotation budgets using a "
            "vision transformer backbone. The paper reports results on a dataset that "
            "is not released publicly and does not provide training cost details. "
            "No code repository is mentioned."
        ),
        keywords=["smoke detection", "transformer", "weak supervision"],
        source_url="https://example.invalid/mock-papers/mock-smoke-2026-07",
        doi=None,
        code_url=None,
    ),
)

SIMULATED_DATA_NOTE = (
    "当前检索结果为本地模拟数据集，来源域名 example.invalid 不可解析，不代表任何真实发表文献。"
)


class MockPaperRepository(BasePaperRepository):
    """基于内存模拟数据的检索实现。"""

    source = "mock"

    def __init__(self, papers: Sequence[Paper] | None = None) -> None:
        self._papers = list(MOCK_PAPERS if papers is None else papers)
        self._by_id = {paper.paper_id: paper for paper in self._papers}

    def get(self, paper_id: str) -> Paper | None:
        return self._by_id.get(paper_id)

    def search_detailed(
        self, queries: Sequence[str], *, year_from: int, year_to: int, limit: int = 10
    ) -> SearchOutcome:
        ranked = rank_papers(
            self._papers, queries, year_from=year_from, year_to=year_to, limit=limit
        )
        return SearchOutcome(
            papers=ranked,
            status="ok" if ranked else "empty",
            source=self.source,
            queries=list(queries),
            considered=len(self._papers),
        )
