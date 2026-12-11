"""The report and Streamlit must present the same findings written to JSON."""

from __future__ import annotations

import json

from streamlit.testing.v1 import AppTest

from research_helpers import HookedModel
from researchpilot.documents.evidence import build_evidence_ref
from researchpilot.findings import CLAIM_VERDICT_LABELS, read_findings
from researchpilot.graph.config import WorkflowConfig
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import run_research
from researchpilot.web.history import TaskHistory
from stage5_fixture import (
    FIXTURE_PAPER_ID,
    TEST_DOCUMENT,
    TEST_PAPER,
    TEST_PARAGRAPHS,
    build_fixture_fulltext,
)


async def test_persisted_findings_match_markdown_and_streamlit(tmp_path):
    paragraph = next(item for item in TEST_PARAGRAPHS if item.paragraph_id == "p0006")
    source = build_evidence_ref(TEST_DOCUMENT, paragraph)
    statement = "The model reports 93.5% accuracy on the SmokeBench test split."
    raw_result = "Raw-only result: 99.98483% accuracy."
    raw_method = "Raw-only method: a method without any citation."
    model = HookedModel(
        hooks={
            "analyzer": lambda request: {
                "paper_id": FIXTURE_PAPER_ID,
                "research_problem": "Smoke detection",
                "method": raw_method,
                "main_results": [raw_result],
                "experimental_evidence": [statement],
                "evidence_details": [source.model_dump(mode="json")],
                "claims": [
                    {
                        "claim_id": "accuracy",
                        "category": "result",
                        "statement": statement,
                        "status": "supported",
                        "evidence_refs": [source.anchor()],
                    }
                ],
                "confidence": 0.7,
            }
        }
    )

    query = "smoke detection experimental results"
    history = TaskHistory(tmp_path / "reports" / "web_tasks")
    task = history.create({"query": query})
    result = await run_research(
        query,
        model=model,
        repository=MockPaperRepository([TEST_PAPER]),
        config=WorkflowConfig(max_retries=0),
        fulltext=build_fixture_fulltext(),
        request_id=task.task_id,
    )
    history.complete(task.task_id, result)

    payload = history.load_result(task.task_id)
    markdown_bytes = history.read_report(task.task_id)
    assert payload is not None
    assert markdown_bytes is not None
    markdown = markdown_bytes.decode("utf-8")
    state = payload["state"]
    assert state["paper_analyses"][0]["main_results"] == [raw_result]

    findings = read_findings(state)
    assert findings.model_dump(mode="json") == state["findings"]
    paper = findings.papers[0]
    claim = paper.claims[0]
    citation = next(item for item in paper.evidence if item.anchor == source.anchor())
    assert claim.claim.statement == statement
    assert claim.claim.evidence_refs == [citation.anchor]
    assert claim.verification is not None
    assert claim.verification.verdict == "verified"
    assert citation.reference is not None
    assert citation.reference.quote == paragraph.text
    assert citation.reference.page_start == paragraph.page_start
    assert citation.verification is not None
    assert citation.verification.verdict == "verified"
    assert findings.verification is not None
    assert findings.verification.scope == "fulltext"

    app = AppTest.from_string(
        f"from researchpilot.web.app import run_app\nrun_app({str(tmp_path)!r})",
        default_timeout=60,
    ).run()
    app.radio[0].set_value("研究结果").run()
    assert not app.exception
    web = "\n".join(node.value for node in [*app.markdown, *app.caption, *app.text])
    claim_row = next(line for line in markdown.splitlines() if line.startswith("| accuracy |"))
    label = CLAIM_VERDICT_LABELS[claim.verification.verdict]
    assert f"| {label} |" in claim_row
    assert label in web
    for expected in (
        claim.claim.statement,
        claim.verification.reason,
        citation.anchor,
        citation.reference.quote,
        f"p.{citation.reference.page_start}",
        citation.verification.reason,
        findings.verification.verification_summary,
    ):
        assert expected in web
        assert expected in markdown
    for raw in (raw_result, raw_method):
        assert raw not in markdown
        assert raw not in web

    app.radio[0].set_value("论文浏览").run()
    assert not app.exception
    papers_page = "\n".join(node.value for node in app.markdown)
    assert raw_method not in papers_page
    assert raw_result not in papers_page

    # Old history files have no findings snapshot. The same source data still reads identically.
    old_state = json.loads(json.dumps(state))
    del old_state["findings"]
    assert read_findings(old_state) == findings


def test_legacy_results_do_not_turn_uncited_context_into_findings():
    paragraph = TEST_PARAGRAPHS[0]
    findings = read_findings(
        {
            "papers": [TEST_PAPER.model_dump(mode="json")],
            "paper_analyses": [
                {"paper_id": FIXTURE_PAPER_ID, "main_results": ["Legacy free-form output."]}
            ],
            "evidence_paragraphs": {FIXTURE_PAPER_ID: [paragraph.model_dump(mode="json")]},
        }
    )

    assert findings.verification is None
    assert not any(paper.claims or paper.evidence for paper in findings.papers)


def test_old_claim_verdict_does_not_follow_replaced_evidence():
    statement = "The paper reports an experimental result."
    old_anchor = f"{FIXTURE_PAPER_ID}#p0006"
    new_anchor = f"{FIXTURE_PAPER_ID}#p0007"
    state = {
        "paper_analyses": [
            {
                "paper_id": FIXTURE_PAPER_ID,
                "claims": [
                    {
                        "claim_id": "result",
                        "category": "result",
                        "statement": statement,
                        "status": "supported",
                        "evidence_refs": [new_anchor],
                    }
                ],
            }
        ],
        "verification_result": {
            "passed": True,
            "verification_summary": "The earlier version passed verification.",
            "claim_verifications": [
                {
                    "paper_id": FIXTURE_PAPER_ID,
                    "claim_id": "result",
                    "statement": statement,
                    "verdict": "verified",
                    "reason": "The earlier citation supported the conclusion.",
                    "evidence_refs": [old_anchor],
                }
            ],
        },
    }

    paper = read_findings(state).papers[0]

    assert paper.claims[0].verification is None
    assert paper.claims[0].claim.evidence_refs == [new_anchor]
    assert [item.anchor for item in paper.evidence] == [new_anchor]
