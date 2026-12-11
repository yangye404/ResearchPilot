from __future__ import annotations

from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.reproduction_setup_retrieval import (
    find_reproduction_settings,
    include_reproduction_settings,
)
from researchpilot.schemas import PaperParagraph, SectionName
from researchpilot.snapshots import CorpusSnapshot

GAP_QUERY = "Which implementation details or reproduction conditions remain undisclosed?"


def paragraph(i: int, text: str, section: SectionName = "experiments", paper_id: str = "paper"):
    return PaperParagraph(paper_id=paper_id, paragraph_id=f"p{i:04d}", section=section, text=text)


def test_find_settings_requires_concrete_values_or_a_runtime_environment():
    runtime = paragraph(1, "We run PyTorch on a single GPU.")
    training = paragraph(2, "We use a batch size of 16 and a learning rate of 0.01.")
    generic = paragraph(3, "The batch size and learning rate are important.")
    single_parameter = paragraph(4, "The batch size is 16. We also tested a batch size of 32.")
    reference = paragraph(5, training.text, "references")

    assert find_reproduction_settings(
        [runtime, training, generic, single_parameter, reference]
    ) == (
        training,
        runtime,
    )


def test_promotes_late_settings_and_preserves_body_evidence_ahead_of_references():
    reference = paragraph(1, "Available online.", "references")
    roadmap = paragraph(2, "Detailed results are shown in section four.", "method")
    code_release = paragraph(3, "We plan to release code.", "introduction")
    training = paragraph(4, "Batch size: 16; learning rate: 0.01.")
    runtime = paragraph(5, "We run PyTorch on a single GPU.")
    ranking = [reference, roadmap, code_release, training]
    settings = (training, runtime)
    scope = {"top_k": 4, "paper_ids": None, "sections": None}

    assert include_reproduction_settings(GAP_QUERY, ranking, settings, **scope) == [
        training,
        runtime,
        roadmap,
        code_release,
    ]
    early_evidence = [roadmap, training, reference, code_release]
    assert (
        include_reproduction_settings(GAP_QUERY, early_evidence, settings, **scope)
        == early_evidence
    )
    assert (
        include_reproduction_settings(
            "What experimental setup was used?", ranking, settings, **scope
        )
        == ranking
    )


def test_shared_retriever_adds_settings_within_the_requested_scope():
    unrelated = paragraph(1, "Missing implementation details are discussed later.", "method")
    local = paragraph(2, "We run PyTorch on a single GPU.", "method")
    other_section = paragraph(3, "Batch size: 32; learning rate: 0.01.")
    other_paper = paragraph(4, "Batch size: 64; learning rate: 0.02.", "method", "other")
    retriever = ParagraphRetriever()
    retriever.prepare(
        CorpusSnapshot.from_paragraphs([unrelated, local, other_section, other_paper])
    )

    ranking = retriever.search(GAP_QUERY, top_k=2, paper_ids=["paper"], sections=["method"])
    assert [p.paragraph_id for p in ranking] == [local.paragraph_id, unrelated.paragraph_id]
