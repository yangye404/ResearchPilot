from __future__ import annotations

import pytest

from researchpilot.embeddings import HashingEmbedding
from researchpilot.paragraph_retrieval import ParagraphRetriever, keyword_rank
from researchpilot.schemas import PaperParagraph, SectionName
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import ParagraphIndex


def paragraph(number: int, text: str, section: SectionName, paper_id: str = "study"):
    return PaperParagraph(
        paper_id=paper_id, paragraph_id=f"p{number:04d}", text=text, section=section
    )


@pytest.mark.parametrize("mode", ["keyword", "bm25", "vector", "hybrid"])
def test_core_method_questions_retrieve_authors_method_descriptions(mode):
    snapshot = CorpusSnapshot.from_paragraphs(
        [
            paragraph(
                1, "The core method proposed by this paper is described below.", "introduction"
            ),
            paragraph(
                2,
                "The rest of this paper is organized as follows. We present the framework.",
                "introduction",
            ),
            paragraph(
                3, "We propose a Bayesian framework that combines three measurements.", "abstract"
            ),
            paragraph(
                4, "The proposed method is a hierarchical model with a shared prior.", "method"
            ),
            paragraph(5, "We propose a core method for fitting a competing prior.", "related_work"),
            paragraph(6, "We propose a different core method based on regression.", "references"),
        ]
    )
    retriever = ParagraphRetriever(index=ParagraphIndex(HashingEmbedding(32)))
    retriever.prepare(snapshot)

    hits = retriever.search("Which core method is proposed by the paper?", mode=mode, top_k=3)
    hit_ids = [p.paragraph_id for p in hits]
    assert hit_ids[0] in {"p0003", "p0004"}
    assert {"p0003", "p0004"} <= set(hit_ids)
    assert len(hit_ids) == len(set(hit_ids)) == 3


def test_method_promotion_is_scoped_and_leaves_input_questions_to_normal_ranking():
    paragraphs = [
        paragraph(1, "The core method takes two inputs: speed and temperature.", "method"),
        paragraph(2, "We propose a framework that uses a neural network.", "abstract"),
        paragraph(
            1, "We propose an independent core method for target prediction.", "method", "other"
        ),
    ]
    retriever = ParagraphRetriever()
    retriever.prepare(CorpusSnapshot.from_paragraphs(paragraphs))

    input_query = "What input information does the model use?"
    assert [p.paragraph_id for p in retriever.search(input_query, paper_ids=["study"])] == [
        p.paragraph_id for p in keyword_rank(paragraphs, input_query, top_k=8, paper_ids=["study"])
    ]
    hits = retriever.search("What is the core method?", paper_ids=["study"], sections=["method"])
    assert [(p.paper_id, p.paragraph_id) for p in hits] == [("study", "p0001")]
