"""Content-addressed document input shared by retrieval and evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ConfigDict

from researchpilot.schemas import FullTextDocument, PaperParagraph

SNAPSHOT_VERSION = 1


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class _SnapshotParagraph(PaperParagraph):
    model_config = ConfigDict(frozen=True)


@dataclass(frozen=True, slots=True)
class SnapshotDocument:
    paper_id: str
    pdf_sha256: str | None
    parser: str
    parser_version: str
    paragraphs: tuple[_SnapshotParagraph, ...] = field(repr=False)
    document_id: str = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _fingerprint(
                {
                    "version": SNAPSHOT_VERSION,
                    "paper_id": self.paper_id,
                    "pdf_sha256": self.pdf_sha256,
                    "parser": self.parser,
                    "parser_version": self.parser_version,
                    "paragraphs": [item.model_dump(mode="json") for item in self.paragraphs],
                }
            ),
        )

    @classmethod
    def from_document(cls, document: FullTextDocument) -> SnapshotDocument:
        ids = {item.paragraph_id for item in document.paragraphs}
        if len(ids) != len(document.paragraphs) or any(
            item.paper_id != document.paper_id for item in document.paragraphs
        ):
            raise ValueError(f"论文 {document.paper_id} 的段落 ID 重复或归属不一致")
        return cls(
            paper_id=document.paper_id,
            pdf_sha256=document.pdf_sha256,
            parser=document.parser,
            parser_version=document.parser_version or "unknown",
            paragraphs=tuple(
                _SnapshotParagraph.model_validate(item.model_dump())
                for item in sorted(document.paragraphs, key=lambda item: item.paragraph_id)
            ),
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "document_id": self.document_id,
            "pdf_sha256": self.pdf_sha256,
            "parser": self.parser,
            "parser_version": self.parser_version,
            "paragraph_count": len(self.paragraphs),
        }


@dataclass(frozen=True, slots=True)
class CorpusSnapshot:
    """The usable documents and exactly the paragraph versions supplied to a ranker."""

    documents: tuple[SnapshotDocument, ...]
    snapshot_id: str = field(init=False)
    paragraphs: tuple[PaperParagraph, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        documents = tuple(sorted(self.documents, key=lambda item: item.paper_id))
        if len({item.paper_id for item in documents}) != len(documents):
            raise ValueError("同一份语料快照不能包含同一论文的多个版本")
        object.__setattr__(self, "documents", documents)
        object.__setattr__(
            self, "paragraphs", tuple(p for doc in documents for p in doc.paragraphs)
        )
        object.__setattr__(
            self,
            "snapshot_id",
            _fingerprint(
                {"version": SNAPSHOT_VERSION, "documents": [d.document_id for d in documents]}
            ),
        )

    @classmethod
    def from_documents(cls, documents: Iterable[FullTextDocument]) -> CorpusSnapshot:
        return cls(tuple(SnapshotDocument.from_document(doc) for doc in documents if doc.usable))

    @classmethod
    def from_paragraphs(
        cls, paragraphs: Iterable[PaperParagraph], *, parser: str = "synthetic"
    ) -> CorpusSnapshot:
        grouped: dict[str, list[PaperParagraph]] = {}
        for paragraph in paragraphs:
            grouped.setdefault(paragraph.paper_id, []).append(paragraph)
        return cls.from_documents(
            FullTextDocument(paper_id=paper_id, parser=parser, status="parsed", paragraphs=items)
            for paper_id, items in grouped.items()
        )

    def metadata(self) -> dict[str, Any]:
        return {
            "schema_version": SNAPSHOT_VERSION,
            "snapshot_id": self.snapshot_id,
            "paragraph_count": len(self.paragraphs),
            "documents": [document.metadata() for document in self.documents],
        }
