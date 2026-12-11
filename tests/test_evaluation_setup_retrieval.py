from __future__ import annotations

import pytest

from researchpilot.embeddings import HashingEmbedding
from researchpilot.evaluation_setup_retrieval import (
    EvaluationSetupEvidence,
    find_evaluation_setup,
    include_evaluation_setup,
)
from researchpilot.paragraph_retrieval import ParagraphRetriever, keyword_rank
from researchpilot.schemas import PaperParagraph, SectionName
from researchpilot.snapshots import CorpusSnapshot
from researchpilot.vector_index import ParagraphIndex


def paragraph(i: int, text: str, section: SectionName = "experiments", paper_id: str = "study"):
    return PaperParagraph(paper_id=paper_id, paragraph_id=f"p{i:04d}", text=text, section=section)


@pytest.mark.parametrize("mode", ["keyword", "bm25", "vector", "hybrid"])
def test_dataset_and_metric_question_retrieves_description_and_metric_caption(mode):
    snapshot = CorpusSnapshot.from_paragraphs(
        [
            paragraph(
                1, "Other studies used different datasets and evaluation metrics.", "related_work"
            ),
            paragraph(2, "6 A. Falcon Dataset The Falcon corpus contains 2,000 examples."),
            paragraph(3, "TABLE Ⅱ F-SCORES FOR THE FALCON CORPUS."),
            paragraph(4, "Base .10 .20 .30 .40 Ours .75 .76 .77 .78"),
        ]
    )
    retriever = ParagraphRetriever(index=ParagraphIndex(HashingEmbedding(32)))
    retriever.prepare(snapshot)

    hits = retriever.search("What datasets and evaluation metrics are used?", mode=mode, top_k=3)
    assert {"p0002", "p0003"} <= {p.paragraph_id for p in hits}
    assert len(hits) == len({p.paragraph_id for p in hits})


def test_present_evidence_is_kept_at_cutoff_and_complete_ranking_stays_identical():
    distractors = [paragraph(i, "General research commentary.") for i in range(1, 5)]
    dataset = paragraph(5, "A. Falcon Dataset Falcon includes annotated clips.")
    metric = paragraph(6, "We report F1 and accuracy.")
    evidence = EvaluationSetupEvidence((dataset,), (metric,))
    query = "What datasets and evaluation metrics are used?"
    options = {"top_k": 5, "paper_ids": None, "sections": None}

    hits = include_evaluation_setup(query, [*distractors, metric], evidence, **options)
    assert hits == [dataset, *distractors[:3], metric]
    assert include_evaluation_setup(query, hits, evidence, **options) == hits


def test_evaluation_setup_respects_filters_and_independent_metric_questions():
    paragraphs = [
        paragraph(1, "Other evaluation metrics are described here.", "method"),
        paragraph(2, "A. Falcon Dataset The Falcon corpus contains 2,000 examples."),
        paragraph(3, "We report F1 and accuracy for the evaluation."),
        paragraph(2, "A. Eagle Dataset Eagle contains images.", paper_id="other"),
    ]
    retriever = ParagraphRetriever()
    retriever.prepare(CorpusSnapshot.from_paragraphs(paragraphs))

    query = "What evaluation metrics are used?"
    assert [p.paragraph_id for p in retriever.search(query, paper_ids=["study"])] == [
        p.paragraph_id for p in keyword_rank(paragraphs, query, top_k=8, paper_ids=["study"])
    ]
    hits = retriever.search(
        "What datasets and evaluation metrics are used?", paper_ids=["study"], sections=["method"]
    )
    assert [(p.paper_id, p.paragraph_id) for p in hits] == [("study", "p0001")]


def test_named_metric_fills_last_uncovered_slot_and_keeps_dataset_ranks():
    overview = paragraph(1, "This section compares the efficiency and accuracy of our model.")
    dataset = paragraph(2, "Table 2: Datasets used in the benchmark. Falcon, Eagle, Osprey.")
    second_dataset = paragraph(3, "We evaluate univariate forecasting on Falcon datasets.")
    equations = paragraph(4, "The encoder projects signals into a latent space.")
    metric = paragraph(5, "We calculate the MSE and MAE of the forecasts as metrics.")
    heading_row = paragraph(6, "Model A B C. Falcon top-1 acc. (%) 81.1 81.2 81.3 81.4.")
    merged_caption = paragraph(7, "Model A 10 B 20. Table 3: We compare Falcon top-1 acc., %.")
    evidence = find_evaluation_setup(
        [overview, dataset, second_dataset, equations, metric, heading_row, merged_caption], ()
    )
    assert evidence.metrics == (metric, heading_row, merged_caption)

    hits = include_evaluation_setup(
        "What datasets and evaluation metrics are used?",
        [dataset, overview, equations, second_dataset],
        evidence,
        top_k=4,
        paper_ids=None,
        sections=None,
    )
    assert hits == [dataset, overview, metric, second_dataset]


def test_dataset_supplement_fills_first_uncovered_slot_and_keeps_metric_ranks():
    metric = paragraph(1, "The main metric is nDCG@10.")
    dataset = paragraph(2, "Falcon Dataset with four evaluation splits.")
    distractor = paragraph(3, "Our encoder has a linear output layer.")
    other_metric = paragraph(4, "We report Recall@10 for the ablation.")
    hits = include_evaluation_setup(
        "What datasets and evaluation metrics are used?",
        [metric, distractor, other_metric],
        find_evaluation_setup([dataset, metric, distractor, other_metric], ()),
        top_k=3,
        paper_ids=None,
        sections=None,
    )
    assert hits == [metric, dataset, other_metric]
