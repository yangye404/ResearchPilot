"""页面状态标签必须忠实反映后端核验结果。"""

from __future__ import annotations

from researchpilot.web.presentation import (
    citation_status,
    pdf_status_display,
    pop_pending_submission,
    queue_pending_submission,
    safe_http_url,
    task_status_display,
    verification_overview,
)


def test_verification_overview_distinguishes_machine_pass_and_missing():
    passed = verification_overview(
        {
            "verification_result": {
                "passed": True,
                "verification_summary": "规则通过",
                "scope": "fulltext",
            }
        }
    )
    failed = verification_overview(
        {"verification_result": {"passed": False, "verification_summary": "有问题"}}
    )
    missing = verification_overview({})

    assert passed["label"] == "机器核验通过"
    assert passed["tone"] == "passed"
    assert "人工复核" not in passed["label"]
    assert failed["label"] == "机器核验未通过"
    assert failed["tone"] == "failed"
    assert missing["status"] == "not_run"
    assert missing["tone"] == "pending"


def test_citation_status_never_upgrades_pending_or_invalid_to_passed():
    verification = {
        "verified_citations": [{"anchor": "p1#p0001"}],
        "invalid_citations": [{"anchor": "p1#p0002"}],
        "mismatched_citations": [{"anchor": "p1#p0003"}],
        "needs_review_citations": [{"anchor": "p1#p0004"}],
    }

    assert citation_status(verification, "p1#p0001") == ("机器核验通过", "passed")
    assert citation_status(verification, "p1#p0002")[1] == "failed"
    assert citation_status(verification, "p1#p0003")[1] == "failed"
    assert citation_status(verification, "p1#p0004") == ("需人工复核", "pending")
    assert citation_status(verification, "p1#p0005") == ("待核验", "pending")
    assert citation_status(None, "p1#p0001") == ("待核验", "pending")


def test_pdf_and_task_statuses_are_faithful():
    assert task_status_display("running")[0] == "运行中"
    assert task_status_display("failed")[0] == "失败"
    assert task_status_display("timed_out") == ("已超时", "failed")
    assert task_status_display("interrupted")[0] == "已中断"
    assert pdf_status_display({"p1": {"status": "parsed", "page_count": 2}}, "p1")[0].startswith(
        "全文已解析"
    )
    assert pdf_status_display({"p1": {"status": "download_failed"}}, "p1")[1] == "failed"
    assert pdf_status_display({}, "p1")[0] == "无全文状态记录"


def test_pending_submission_is_consumed_exactly_once():
    state = {}

    assert queue_pending_submission(state, {"query": "one"}) is True
    assert queue_pending_submission(state, {"query": "two"}) is False
    assert pop_pending_submission(state) == {"query": "one"}
    assert pop_pending_submission(state) is None
    assert queue_pending_submission(state, {"query": "next"}) is True


def test_safe_http_url_rejects_non_http_values():
    assert safe_http_url("https://arxiv.org/abs/1234.5678") == "https://arxiv.org/abs/1234.5678"
    assert safe_http_url("javascript:alert(1)") is None
    assert safe_http_url("") is None
