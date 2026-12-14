"""B13-B24 与 D36-D40：LangGraph 工作流行为测试。"""

from __future__ import annotations

import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from research_helpers import HookedModel, rework_verifier
from researchpilot.agents.model import ModelOutputError
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.agents.planner import PlanValidationError
from researchpilot.graph.build import build_research_graph
from researchpilot.graph.config import WorkflowConfig
from researchpilot.graph.nodes import WorkflowDeps
from researchpilot.report import DISCLAIMER
from researchpilot.repositories import MockPaperRepository
from researchpilot.research import build_initial_state, run_research

QUERY = "请分析 2024—2026 年深度学习烟雾检测研究，比较方法特点，并评估论文的复现难度。"


async def _run(model=None, **config_overrides):
    return await run_research(QUERY, model=model, config=WorkflowConfig(**config_overrides))


async def test_full_workflow_runs_end_to_end():
    result = await _run()
    assert result.status == "report_ready"
    nodes = result.node_names
    for expected in (
        "plan_research",
        "retrieve_papers",
        "analyze_papers",
        "assess_reproduction",
        "aggregate_results",
        "verify_evidence",
        "generate_report",
    ):
        assert expected in nodes
    assert nodes[-1] == "generate_report"
    assert result.state["research_plan"]["topic"] == "深度学习烟雾检测"
    assert len(result.state["papers"]) == 3


async def test_planning_failure_terminates_with_failure_report():
    model = HookedModel(fail_roles={"planner": PlanValidationError("无法解析计划")})
    result = await _run(model)
    assert result.status == "failed"
    assert not result.succeeded
    assert "失败" in result.report_markdown
    assert "plan_validation" in {error["category"] for error in result.errors}


async def test_no_results_produces_honest_empty_report():
    result = await run_research(
        "请分析 2024—2026 年量子纠缠与拓扑绝缘体研究",
        config=WorkflowConfig(),
    )
    assert result.status == "report_ready"
    assert result.state["papers"] == []
    assert "未检索到匹配论文" in result.report_markdown
    assert "generate_report" in result.node_names
    assert "analyze_papers" not in result.node_names


async def test_both_professional_branches_execute():
    result = await _run()
    assert {"analyze_papers", "assess_reproduction"} <= set(result.node_names)


async def test_both_branch_results_are_preserved():
    result = await _run()
    analyses = result.state["paper_analyses"]
    assessments = result.state["reproduction_assessments"]
    assert len(analyses) == 3
    assert len(assessments) == 3
    assert {item["paper_id"] for item in analyses} == {item["paper_id"] for item in assessments}


async def test_one_branch_failure_keeps_the_other_branch_results():
    model = HookedModel(fail_roles={"analyzer": ModelOutputError("分析不可用")})
    result = await _run(model, max_retries=0)
    assert result.state["paper_analyses"] == []
    assert len(result.state["reproduction_assessments"]) == 3
    assert result.status == "report_ready_with_issues"
    assert "model_output_parse" in {error["category"] for error in result.errors}


async def test_verification_failure_triggers_rework():
    model = HookedModel(hooks={"verifier": rework_verifier})
    result = await _run(model, max_retries=1)
    assert "prepare_rework" in result.node_names
    assert result.state["retry_count"] == 1
    assert result.status == "report_ready_with_issues"
    requests = [r for r in model.requests if r.role == "analyzer"]
    retries = [r for r in requests if "rework_feedback" in r.payload]
    assert len(retries) == 1
    assert retries[0].payload["paper"]["paper_id"] == result.state["papers"][0]["paper_id"]
    assert retries[0].payload["rework_feedback"] == [
        "analysis_unsupported_numeric_claim: 测试注入：需要返工的证据缺口"
    ]


async def test_retry_cap_stops_the_loop():
    model = HookedModel(hooks={"verifier": rework_verifier})
    result = await _run(model, max_retries=2)
    assert result.state["retry_count"] == 2
    assert result.node_names.count("prepare_rework") == 2
    assert result.status == "report_ready_with_issues"


async def test_unrecoverable_budget_failure_is_identifiable():
    result = await _run(max_model_calls=1)
    assert result.status == "failed"
    assert "失败" in result.report_markdown
    categories = {error["category"] for error in result.errors}
    assert "model_budget_exceeded" in categories


async def test_workflow_never_exceeds_the_trace_bound():
    model = HookedModel(hooks={"verifier": rework_verifier})
    result = await _run(model, max_retries=3)
    assert len(result.trace) < 40
    assert result.node_names.count("prepare_rework") <= 3


async def test_rework_does_not_duplicate_paper_results():
    model = HookedModel(hooks={"verifier": rework_verifier})
    result = await _run(model, max_retries=1)
    analyses = result.state["paper_analyses"]
    assessments = result.state["reproduction_assessments"]
    assert len(analyses) == len({item["paper_id"] for item in analyses}) == 3
    assert len(assessments) == len({item["paper_id"] for item in assessments}) == 3


async def test_execution_trace_records_expected_metadata():
    result = await _run()
    for item in result.trace:
        assert {"node", "status", "duration_ms", "summary"} <= set(item)
        assert item["status"] in {"ok", "error"}
        assert isinstance(item["duration_ms"], float)


async def test_state_is_json_serializable():
    result = await _run()
    text = json.dumps(result.to_dict(), ensure_ascii=False)
    assert '"paper_analyses"' in text
    assert len(text) > 1000


async def test_checkpointer_isolates_threads():
    deps = WorkflowDeps.from_model(OfflineResearchModel(), MockPaperRepository(), max_calls=40)
    graph = build_research_graph(
        deps, WorkflowConfig(max_model_calls=40), checkpointer=MemorySaver()
    )
    await graph.ainvoke(
        build_initial_state("问题一：烟雾检测", request_id="t1"),
        {"configurable": {"thread_id": "t1"}},
    )
    await graph.ainvoke(
        build_initial_state("问题二：烟雾检测", request_id="t2"),
        {"configurable": {"thread_id": "t2"}},
    )
    state1 = graph.get_state({"configurable": {"thread_id": "t1"}})
    state2 = graph.get_state({"configurable": {"thread_id": "t2"}})
    assert state1.values["request_id"] == "t1"
    assert state2.values["request_id"] == "t2"
    assert state1.values["user_query"] != state2.values["user_query"]


async def test_workflow_output_contains_no_credentials():
    result = await _run()
    text = json.dumps(result.to_dict(), ensure_ascii=False)
    for marker in ("sk-", "Authorization", "Bearer", "RESEARCHPILOT_API_KEY"):
        assert marker not in text
    assert "sk-" not in result.report_markdown


async def test_offline_workflow_never_touches_network(monkeypatch):
    async def boom(*args, **kwargs):
        raise AssertionError("离线工作流不应发起网络请求")

    monkeypatch.setattr(httpx.AsyncClient, "request", boom)
    monkeypatch.setattr(httpx.AsyncClient, "send", boom)

    result = await _run()
    assert result.succeeded


async def test_report_declares_simulated_data():
    result = await _run()
    report = result.report_markdown
    assert DISCLAIMER in report
    assert "模拟" in report
    assert "example.invalid" in report
    assert "未读取全文" in report
    assert "不得用于学术引用" in report


async def test_empty_query_is_rejected():
    with pytest.raises(ValueError):
        await run_research("   ")


def test_workflow_config_rejects_invalid_limits():
    with pytest.raises(ValueError):
        WorkflowConfig(max_retries=-1)
    with pytest.raises(ValueError):
        WorkflowConfig(max_model_calls=0)
