"""Snapshot identity is derived from the indexed document versions."""

import pytest
from pydantic import ValidationError

from researchpilot.schemas import FullTextDocument, PaperParagraph
from researchpilot.snapshots import CorpusSnapshot


def _document(paper_id: str) -> FullTextDocument:
    return FullTextDocument(
        paper_id=paper_id,
        status="parsed",
        pdf_sha256="a" * 64,
        parser_version="1.28.2",
        paragraphs=[
            PaperParagraph(paper_id=paper_id, paragraph_id="p0001", text="First paragraph."),
            PaperParagraph(paper_id=paper_id, paragraph_id="p0002", text="Second paragraph."),
        ],
    )


def test_snapshot_identity_ignores_input_order_and_local_bookkeeping():
    first, second = _document("paper-a"), _document("paper-b")
    original = CorpusSnapshot.from_documents([second, first])
    first.paragraphs.reverse()
    first.local_path = "alternate-path.pdf"
    first.from_cache = True

    same_corpus = CorpusSnapshot.from_documents([first, second])

    assert original.metadata() == same_corpus.metadata()
    assert [item.paragraph_id for item in original.paragraphs] == ["p0001", "p0002"] * 2


def test_snapshot_identity_covers_pdf_parser_and_paragraph_metadata():
    document = _document("paper-a")
    snapshot = CorpusSnapshot.from_documents([document])
    for change in ({"pdf_sha256": "b" * 64}, {"parser_version": "1.29"}):
        modified = document.model_copy(update=change)
        assert CorpusSnapshot.from_documents([modified]).snapshot_id != snapshot.snapshot_id

    document.paragraphs[0].page_start = document.paragraphs[0].page_end = 2
    document.paragraphs[0].section = "method"
    updated = CorpusSnapshot.from_documents([document])

    assert updated.snapshot_id != snapshot.snapshot_id
    assert snapshot.paragraphs[0].page_start == 1
    assert updated.paragraphs[0].page_start == 2
    with pytest.raises(ValidationError):
        snapshot.paragraphs[0].text = "A different paragraph."
