"""真实评估测试使用的明确测试夹具。

这些论文和段落只用于验证加载、校验与指标管线，**不是真实论文**，
也不应作为真实评估结果引用。
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def paragraph_record(
    paper_id: str,
    paragraph_id: str,
    text: str,
    *,
    section: str = "method",
    page: int = 1,
) -> dict[str, Any]:
    return {
        "paper_id": paper_id,
        "paragraph_id": paragraph_id,
        "section": section,
        "page_start": page,
        "page_end": page,
        "text": text,
    }


def paper_record(
    paper_id: str,
    paragraphs: list[dict[str, Any]],
    *,
    title: str | None = None,
    pdf_path: str | None = None,
    pdf_sha256: str | None = None,
) -> dict[str, Any]:
    digest = hashlib.sha256(f"test-fixture:{paper_id}".encode()).hexdigest()
    return {
        "paper": {
            "paper_id": paper_id,
            "title": title or f"Test-only evaluation paper {paper_id}",
            "authors": ["Test Author"],
            "year": 2024,
            "abstract": "Test fixture for the retrieval evaluation pipeline.",
            "keywords": ["test fixture"],
            "source_url": f"https://example.invalid/abs/{paper_id}",
            "pdf_url": None,
            "source": "test-fixture",
            "is_simulated": False,
            "categories": ["test"],
        },
        "pdf_sha256": pdf_sha256 or digest,
        "pdf_path": pdf_path,
        "license": "test fixture only; not a real paper",
        "parser": "pymupdf",
        "parser_version": "test-fixture",
        "parser_config": {"max_paragraph_chars": 1200},
        "retrieved_at": "2026-10-17T12:00:00+08:00",
        "paragraphs": paragraphs,
    }


def query_record(
    query_id: str,
    text: str,
    category: str,
    labels: list[tuple[str, str, str]],
) -> dict[str, Any]:
    return {
        "query_id": query_id,
        "text": text,
        "category": category,
        "notes": "test fixture",
        "relevant": [
            {
                "paper_id": paper_id,
                "paragraph_id": paragraph_id,
                "status": status,
                "rationale": "test fixture relevance",
            }
            for paper_id, paragraph_id, status in labels
        ],
    }


def default_papers() -> list[dict[str, Any]]:
    return [
        paper_record(
            "test-paper-a",
            [
                paragraph_record(
                    "test-paper-a",
                    "p0001",
                    "We detect wildfire smoke in surveillance video using a lightweight network.",
                    section="abstract",
                ),
                paragraph_record(
                    "test-paper-a",
                    "p0002",
                    "A temporal attention module aggregates consecutive frames "
                    "for slow moving smoke plumes.",
                ),
                paragraph_record(
                    "test-paper-a",
                    "p0003",
                    "The detector reaches 94.2 percent accuracy at 12 frames per "
                    "second on SmokeBench.",
                    section="experiments",
                ),
            ],
        ),
        paper_record(
            "test-paper-b",
            [
                paragraph_record(
                    "test-paper-b",
                    "p0001",
                    "We quantize the backbone to int8 and prune channels for embedded GPUs.",
                ),
                paragraph_record(
                    "test-paper-b",
                    "p0002",
                    "Quantization improves latency but reduces recall on small plumes.",
                    section="discussion",
                ),
            ],
        ),
        paper_record(
            "test-paper-c",
            [
                paragraph_record(
                    "test-paper-c",
                    "p0001",
                    "The SmokeBench dataset contains annotated wildfire video frames.",
                    section="experiments",
                ),
                paragraph_record(
                    "test-paper-c",
                    "p0002",
                    "A vision transformer is fine-tuned with weak supervision and pseudo labels.",
                ),
            ],
        ),
    ]


def default_queries() -> list[dict[str, Any]]:
    return [
        query_record(
            "q-method",
            "temporal attention smoke detection",
            "method",
            [("test-paper-a", "p0002", "confirmed")],
        ),
        query_record(
            "q-metric",
            "what accuracy and speed does the detector reach",
            "metric",
            [("test-paper-a", "p0003", "confirmed")],
        ),
        query_record(
            "q-cross-paper",
            "trade-offs of quantization on small devices",
            "cross_paper",
            [
                ("test-paper-b", "p0001", "confirmed"),
                ("test-paper-b", "p0002", "confirmed"),
            ],
        ),
        query_record(
            "q-dataset",
            "which annotated wildfire video dataset is used",
            "dataset",
            [("test-paper-c", "p0001", "confirmed")],
        ),
        query_record(
            "q-candidate-only",
            "candidate only query about accuracy",
            "metric",
            [("test-paper-a", "p0003", "candidate")],
        ),
    ]


def write_dataset(
    directory: Path,
    *,
    papers: list[dict[str, Any]] | None = None,
    queries: list[dict[str, Any]] | None = None,
    manifest: dict[str, Any] | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    if manifest is not None:
        (directory / "dataset.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    corpus = papers if papers is not None else default_papers()
    query_items = queries if queries is not None else default_queries()
    (directory / "corpus.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in corpus) + "\n",
        encoding="utf-8",
    )
    (directory / "queries.jsonl").write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in query_items) + "\n",
        encoding="utf-8",
    )
    return directory
