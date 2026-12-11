"""LangGraph 图构建。

拓扑（→ 表示静态边，⇒ 表示条件边）::

    START → plan_research
    plan_research ⇒ retrieve_papers | handle_failure
    retrieve_papers ⇒ fetch_fulltext | generate_report
    fetch_fulltext → [analyze_papers, assess_reproduction]
    analyze_papers        → aggregate_results
    assess_reproduction   → aggregate_results
    aggregate_results ⇒ verify_evidence | handle_failure
    verify_evidence ⇒ generate_report | prepare_rework
    prepare_rework ⇒ [analyze_papers] / [assess_reproduction] / 两者
    generate_report → END
    handle_failure  → END

两条分析分支是**真正的并行**：它们由同一个 fan-out 触发，写入不同状态字段，
``aggregate_results`` 会等待两者都完成后才执行。
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from researchpilot.graph.config import WorkflowConfig
from researchpilot.graph.nodes import ResearchNodes, WorkflowDeps
from researchpilot.graph.routing import (
    make_route_after_verify,
    route_after_aggregate,
    route_after_plan,
    route_after_retrieve,
    route_after_rework,
)
from researchpilot.graph.state import ResearchState
from researchpilot.runtime import RunContext


def build_research_graph(
    deps: WorkflowDeps,
    config: WorkflowConfig | None = None,
    *,
    checkpointer: Any = None,
    runtime: RunContext | None = None,
):
    """编译研究工作流图。

    ``checkpointer`` 传入 LangGraph 官方的 saver（例如 ``MemorySaver``）即可
    在同一个进程内按 ``thread_id`` 保存/恢复状态。
    """
    config = config or WorkflowConfig()
    nodes = ResearchNodes(deps, config, runtime=runtime)

    graph = StateGraph(ResearchState)
    graph.add_node("plan_research", nodes.plan_research)
    graph.add_node("retrieve_papers", nodes.retrieve_papers)
    graph.add_node("fetch_fulltext", nodes.fetch_fulltext)
    graph.add_node("analyze_papers", nodes.analyze_papers)
    graph.add_node("assess_reproduction", nodes.assess_reproduction)
    graph.add_node("aggregate_results", nodes.aggregate_results)
    graph.add_node("verify_evidence", nodes.verify_evidence)
    graph.add_node("prepare_rework", nodes.prepare_rework)
    graph.add_node("generate_report", nodes.generate_report)
    graph.add_node("handle_failure", nodes.handle_failure)

    graph.add_edge(START, "plan_research")
    graph.add_conditional_edges(
        "plan_research",
        route_after_plan,
        ["retrieve_papers", "handle_failure"],
    )
    graph.add_conditional_edges(
        "retrieve_papers",
        route_after_retrieve,
        [
            "fetch_fulltext",
            "generate_report",
            "handle_failure",
        ],
    )
    # 全文准备完成后才 fan-out，两条分析分支仍然并行。
    graph.add_edge("fetch_fulltext", "analyze_papers")
    graph.add_edge("fetch_fulltext", "assess_reproduction")
    graph.add_edge("analyze_papers", "aggregate_results")
    graph.add_edge("assess_reproduction", "aggregate_results")
    graph.add_conditional_edges(
        "aggregate_results",
        route_after_aggregate,
        ["verify_evidence", "handle_failure"],
    )
    graph.add_conditional_edges(
        "verify_evidence",
        make_route_after_verify(config),
        ["generate_report", "prepare_rework"],
    )
    graph.add_conditional_edges(
        "prepare_rework",
        route_after_rework,
        ["analyze_papers", "assess_reproduction"],
    )
    graph.add_edge("generate_report", END)
    graph.add_edge("handle_failure", END)

    return graph.compile(checkpointer=checkpointer)


__all__ = ["build_research_graph"]
