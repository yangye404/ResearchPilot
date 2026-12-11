"""阶段五专用的测试论文夹具（不是真实论文）。"""

from __future__ import annotations

from pathlib import Path

from researchpilot.documents import FetchResult, FullTextService
from researchpilot.schemas import FullTextDocument, Paper, PaperParagraph

FIXTURE_PAPER_ID = "stage5-test-only-001"

TEST_PAPER = Paper(
    paper_id=FIXTURE_PAPER_ID,
    title="[TEST FIXTURE ONLY] Temporal Smoke Detection",
    authors=["Fixture Author"],
    year=2025,
    abstract=(
        "We study smoke detection under limited annotation budgets. "
        "We propose a lightweight temporal detector and evaluate it on SmokeBench. "
        "The abstract does not state software versions or dataset licensing."
    ),
    keywords=["smoke detection", "temporal model"],
    source_url="https://example.invalid/stage5/test-only",
    pdf_url="https://example.invalid/stage5/test-only.pdf",
    code_url=None,
    is_simulated=True,
    source="test_fixture",
)

TEST_PARAGRAPHS = [
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0001",
        section="abstract",
        page_start=1,
        page_end=1,
        text=(
            "We study smoke detection under limited annotation budgets and propose a "
            "lightweight temporal detector for early wildfire smoke recognition."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0002",
        section="introduction",
        page_start=1,
        page_end=1,
        text=(
            "Early smoke detection is critical for fire safety, but visual conditions "
            "can change rapidly across scenes."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0003",
        section="related_work",
        page_start=1,
        page_end=1,
        text=(
            "Prior single-frame detectors are limited under low illumination and often "
            "miss small distant plumes."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0004",
        section="method",
        page_start=2,
        page_end=2,
        text=(
            "The architecture combines a MobileNetV3 encoder with a temporal attention "
            "module that aggregates three consecutive frames."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0005",
        section="experiments",
        page_start=2,
        page_end=2,
        text=(
            "We evaluate on SmokeBench using accuracy and F1, with a fixed "
            "70/15/15 train/validation/test split."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0006",
        section="results",
        page_start=2,
        page_end=2,
        text=("The model reports 93.5% accuracy and 0.91 F1 on the SmokeBench test split."),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0007",
        section="results",
        page_start=2,
        page_end=2,
        text=(
            "An ablation without temporal attention reduces accuracy to 87.2% on the "
            "same test split."
        ),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0008",
        section="discussion",
        page_start=3,
        page_end=3,
        text=("A limitation is sensitivity to night-time illumination and small distant plumes."),
    ),
    PaperParagraph(
        paper_id=FIXTURE_PAPER_ID,
        paragraph_id="p0009",
        section="conclusion",
        page_start=3,
        page_end=3,
        text=(
            "The system runs at 42 FPS on a single GPU, but training duration and "
            "software versions are not reported."
        ),
    ),
]

TEST_DOCUMENT = FullTextDocument(
    paper_id=FIXTURE_PAPER_ID,
    title=TEST_PAPER.title,
    source_url=TEST_PAPER.source_url,
    pdf_url=TEST_PAPER.pdf_url,
    status="parsed",
    parser="test_fixture",
    parser_version="1",
    page_count=3,
    paragraphs=TEST_PARAGRAPHS,
)


class _FixtureFetcher:
    cache_dir = Path("stage5-fixture-cache")

    def fetch(self, paper: Paper, *, force: bool = False) -> FetchResult:
        return FetchResult(
            path=self.cache_dir / f"{paper.paper_id}.pdf",
            from_cache=True,
            byte_size=2048,
        )

    def invalidate(self, paper_id: str) -> None:
        return None

    def close(self) -> None:
        return None


def build_fixture_fulltext() -> FullTextService:
    """构造完全离线的全文服务；不读取 PDF、不访问网络。"""

    def parser(*args, **kwargs) -> FullTextDocument:
        return TEST_DOCUMENT.model_copy(deep=True)

    return FullTextService(_FixtureFetcher(), parser=parser, max_papers=5)
