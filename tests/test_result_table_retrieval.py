from __future__ import annotations

import pytest

from researchpilot.embeddings import HashingEmbedding
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.schemas import PaperParagraph
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import ParagraphIndex


def paragraph(i, text, *, section="experiments", paper_id="study"):
    return PaperParagraph(paper_id=paper_id, paragraph_id=f"p{i:04d}", section=section, text=text)


def test_result_questions_retrieve_numeric_bodies_in_all_four_strategies():
    snapshot = CorpusSnapshot.from_paragraphs(
        [
            paragraph(1, "The experimental results will be reported later.", section="method"),
            paragraph(2, "The experimental results are reported in Table IV."),
            paragraph(3, "TABLE Ⅱ F-SCORES FOR DIFFERENT METHODS."),
            paragraph(4, "A .20 .30 .40 .50 B .60 .70 .80 .90"),
            paragraph(5, "TABLE Ⅲ LATENCY AND THROUGHPUT. A 10 15 20 25"),
            paragraph(6, "Table IV. Ablation comparison."),
            paragraph(7, "Variant A 0.80 0.82 0.83 0.84"),
        ]
    )
    retriever = ParagraphRetriever(index=ParagraphIndex(HashingEmbedding(32)))
    retriever.prepare(snapshot)

    for mode in ("keyword", "bm25", "vector", "hybrid"):
        hits = retriever.search("What quantitative outcomes are reported?", mode=mode, top_k=5)
        assert hits[0].paragraph_id in {"p0004", "p0005", "p0007"}
        assert {"p0004", "p0005", "p0007"} <= {item.paragraph_id for item in hits}
        assert len(hits) == len({item.paragraph_id for item in hits})


def test_result_table_promotion_respects_filters_and_leaves_nonresult_queries_alone():
    snapshot = CorpusSnapshot.from_paragraphs(
        [
            paragraph(
                1,
                "Experimental results and the evaluation metrics are covered below.",
                section="method",
            ),
            paragraph(2, "Table 2. Accuracy comparison."),
            paragraph(3, "Trial A 0.70 0.80 0.90 0.95"),
            paragraph(1, "Table 1. Evaluation results. X 15 25 35 45", paper_id="other"),
        ]
    )
    retriever = ParagraphRetriever()
    retriever.prepare(snapshot)

    hits = retriever.search("What evaluation metrics are used?", top_k=1, paper_ids=["study"])
    assert [p.paragraph_id for p in hits] == ["p0001"]
    hits = retriever.search(
        "What experimental results are reported?", top_k=3, paper_ids=["study"], sections=["method"]
    )
    assert [p.paragraph_id for p in hits] == ["p0001"]
    hits = retriever.search("报告了哪些实验结果？", top_k=1, paper_ids=["study"])
    assert [p.paragraph_id for p in hits] == ["p0003"]


@pytest.mark.parametrize("caption", ["Table 1. Model dimensions.", "Table 1. Analysis results."])
def test_table_followup_does_not_take_numeric_body_from_a_different_paper(caption):
    retriever = ParagraphRetriever()
    retriever.prepare(
        CorpusSnapshot.from_paragraphs(
            [paragraph(1, caption), paragraph(1, "A 10 20 30 40", paper_id="unrelated")]
        )
    )

    hits = retriever.search("What experimental results are reported?", top_k=1)
    assert all(paper.paper_id == "study" for paper in hits)
