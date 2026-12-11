"""工作流共享状态。

设计约束：

* 状态只保存**可 JSON 序列化**的数据（Pydantic 模型先 ``model_dump``），
  这样 checkpointer 可以直接持久化，不需要额外序列化器；
* 并行分支写不同字段（``paper_analyses`` / ``reproduction_assessments``），
  从结构上避免并发写冲突；
* 同名论文的结果通过 ``merge_by_paper_id`` 合并，返工时替换而不是追加，
  因此不会重复累加；
* ``execution_trace`` 与 ``errors`` 用 ``operator.add`` 追加，
  并行分支各自写入互不覆盖。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def merge_by_paper_id(
    left: list[dict[str, Any]] | None, right: list[dict[str, Any]] | None
) -> list[dict[str, Any]]:
    """按 ``paper_id`` 合并两份结果；后写入的同 ID 结果替换旧值。"""
    if not left:
        return list(right or [])
    if not right:
        return list(left)
    merged: dict[str, dict[str, Any]] = {item["paper_id"]: item for item in left}
    for item in right:
        merged[item["paper_id"]] = item
    return list(merged.values())


class ResearchState(TypedDict, total=False):
    """研究工作流的共享状态。

    节点写入约定：

    * ``plan_research`` -> ``research_plan``, ``status``
    * ``retrieve_papers`` -> ``papers``, ``data_source_note``, ``status``
    * ``fetch_fulltext`` -> ``fulltext_status``, ``retrieval_snapshot``, ``evidence_paragraphs``
    * ``analyze_papers`` -> ``paper_analyses``, ``errors``, ``status``
    * ``assess_reproduction`` -> ``reproduction_assessments``, ``errors``, ``status``
    * ``aggregate_results`` -> ``aggregate_summary``, ``status``
    * ``verify_evidence`` -> ``verification_result``, ``errors``, ``status``
    * ``prepare_rework`` -> ``retry_count``, ``rework_paper_ids``, ``status``
    * ``generate_report`` / ``handle_failure`` -> ``findings``, ``final_report``, ``status``

    所有节点都会追加 ``execution_trace``。
    """

    request_id: str
    user_query: str
    started_at: float

    research_plan: dict[str, Any] | None
    papers: list[dict[str, Any]]
    search_outcome: dict[str, Any] | None
    fulltext_status: dict[str, dict[str, Any]]
    retrieval_snapshot: dict[str, Any] | None
    evidence_paragraphs: dict[str, list[dict[str, Any]]]
    paper_analyses: Annotated[list[dict[str, Any]], merge_by_paper_id]
    reproduction_assessments: Annotated[list[dict[str, Any]], merge_by_paper_id]
    aggregate_summary: dict[str, Any] | None
    verification_result: dict[str, Any] | None
    findings: dict[str, Any]
    final_report: str

    errors: Annotated[list[dict[str, Any]], operator.add]
    execution_trace: Annotated[list[dict[str, Any]], operator.add]

    retry_count: int
    rework_paper_ids: list[str]
    rework_branches: list[str]
    status: str
    data_source_note: str
    model_stats: dict[str, Any]
