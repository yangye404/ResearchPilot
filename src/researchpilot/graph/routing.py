"""条件路由。

路由函数只读取状态、返回下一个节点名（或节点名列表），不产生副作用。
所有循环都由 ``max_retries`` 显式封顶。
"""

from __future__ import annotations

from collections.abc import Sequence

from researchpilot.graph.config import WorkflowConfig
from researchpilot.graph.state import ResearchState
from researchpilot.schemas import VerificationIssue

ANALYSIS_BRANCH = "analyze_papers"
REPRODUCTION_BRANCH = "assess_reproduction"


def route_after_plan(state: ResearchState) -> str:
    return "retrieve_papers" if state.get("status") == "planned" else "handle_failure"


def route_after_retrieve(state: ResearchState) -> list[str]:
    """有结果则先尝试获取全文，无结果直接出报告。"""
    if state.get("status") == "failed":
        return ["handle_failure"]
    if not state.get("papers"):
        return ["generate_report"]
    return ["fetch_fulltext"]


def route_after_aggregate(state: ResearchState) -> str:
    return "handle_failure" if state.get("status") == "failed" else "verify_evidence"


def decide_branches(issues: Sequence[VerificationIssue]) -> list[str]:
    """根据问题类型决定返工哪些分支。"""
    branches: list[str] = []
    for issue in issues:
        if not issue.requires_rework:
            continue
        if issue.issue_type.startswith("reproduction"):
            if REPRODUCTION_BRANCH not in branches:
                branches.append(REPRODUCTION_BRANCH)
        elif issue.issue_type.startswith("analysis"):
            if ANALYSIS_BRANCH not in branches:
                branches.append(ANALYSIS_BRANCH)
        else:
            # 无法判定归属的问题（如引用了不存在的论文）两条分支都重跑。
            for name in (ANALYSIS_BRANCH, REPRODUCTION_BRANCH):
                if name not in branches:
                    branches.append(name)
    return branches or [ANALYSIS_BRANCH, REPRODUCTION_BRANCH]


def make_route_after_verify(config: WorkflowConfig):
    """生成带重试上限的核验后路由。"""

    def route_after_verify(state: ResearchState) -> str:
        verification = state.get("verification_result") or {}
        if verification.get("passed"):
            return "generate_report"
        if not verification.get("retry_recommended"):
            return "generate_report"
        if state.get("retry_count", 0) >= config.max_retries:
            return "generate_report"
        if state.get("status") == "failed":
            return "generate_report"
        return "prepare_rework"

    return route_after_verify


def route_after_rework(state: ResearchState) -> list[str]:
    branches = state.get("rework_branches") or [ANALYSIS_BRANCH, REPRODUCTION_BRANCH]
    return [branch for branch in branches if branch in {ANALYSIS_BRANCH, REPRODUCTION_BRANCH}]
