from __future__ import annotations

from researchpilot.model_input_retrieval import find_input_descriptions, include_model_inputs
from researchpilot.paragraph_retrieval import ParagraphRetriever
from researchpilot.schemas import PaperParagraph, SectionName
from researchpilot.snapshots import CorpusSnapshot


def paragraph(i: int, text: str, section: SectionName = "method", paper_id: str = "study"):
    return PaperParagraph(paper_id=paper_id, paragraph_id=f"p{i:04d}", section=section, text=text)


def test_input_descriptions_prioritize_routing_and_sampling_over_caption():
    sampling = paragraph(1, "An input video is split into eight segments and one frame is sampled.")
    routing = paragraph(2, "RGB frames and residual frames are processed by two network branches.")
    caption = paragraph(3, "Figure 1. Input RGB frames and corresponding residual frames.")
    visualization = paragraph(4, "Figure 2. Attention visualization of regions in input frames.")
    reference = paragraph(5, "Input frames are fed to the encoder.", "references")

    evidence = find_input_descriptions([sampling, routing, caption, visualization, reference])

    assert evidence == (routing, sampling, caption)


def test_input_supplement_respects_scope_and_leaves_existing_input_evidence_in_place():
    narrative = paragraph(1, "The model contains several residual blocks.")
    existing = paragraph(2, "Figure 1. Input RGB frames.")
    direct = paragraph(3, "RGB frames are fed into the spatial network.")
    foreign = paragraph(4, "Audio signals are fed into the second encoder.", paper_id="other")
    evidence = find_input_descriptions([foreign, existing, direct])
    query = "What input information does the model use?"
    options = {"top_k": 2, "paper_ids": ["study"], "sections": None}

    assert include_model_inputs(query, [narrative, existing], evidence, **options) == [
        narrative,
        existing,
    ]
    assert include_model_inputs(query, [narrative], evidence, **options) == [direct, existing]
    assert include_model_inputs(
        "What experimental results are reported?", [narrative], evidence, **options
    ) == [narrative]


def test_shared_retriever_can_recall_input_evidence_without_query_token_matches():
    narrative = paragraph(1, "The model uses information to generate feature maps.")
    direct = paragraph(2, "RGB frames and residual frames are processed by two network branches.")
    retriever = ParagraphRetriever()
    retriever.prepare(CorpusSnapshot.from_paragraphs([narrative, direct]))

    assert [
        p.paragraph_id
        for p in retriever.search(
            "What input information does the model use?", top_k=2, paper_ids=["study"]
        )
    ] == ["p0002", "p0001"]


def test_author_input_evidence_keeps_its_rank_ahead_of_prior_work_and_results():
    patching = paragraph(
        1,
        "Our work builds upon ViT. The input image is decomposed into RGB patches.",
        "related_work",
    )
    prompting = paragraph(
        2, "The input and label texts are converted to sentences using a prompt template."
    )
    previous = paragraph(
        3, "Their paper uses patches as model inputs and reports high accuracy.", "introduction"
    )
    result = paragraph(
        4,
        "Table 3: We compare accuracy when embeddings are used as inputs.",
        "experiments",
    )
    result_body = paragraph(
        5,
        "0.72 0.81 0.84 Table 4. We sampled frames to vary the number of input tokens.",
        "experiments",
    )
    contrast = paragraph(
        6,
        "We formulate text classification as embedding matching between input and label texts.",
        "experiments",
    )
    descriptions = find_input_descriptions(
        [previous, result, result_body, contrast, patching, prompting]
    )
    assert descriptions == (patching, prompting)

    for direct in (patching, prompting):
        ranking = [direct, previous, result]
        assert (
            include_model_inputs(
                "What input information does the model use?",
                ranking,
                descriptions,
                top_k=3,
                paper_ids=None,
                sections=None,
            )
            == ranking
        )
