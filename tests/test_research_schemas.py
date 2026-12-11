"""A1-A3：研究规划与领域模型的结构校验。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from researchpilot.agents.planner import PlanValidationError, build_plan
from researchpilot.schemas import Paper, ResearchPlan


def test_valid_raw_plan_produces_all_required_fields():
    plan = build_plan(
        {
            "research_question": "比较 2024-2026 年烟雾检测方法",
            "topic": "烟雾检测",
            "year_from": 2024,
            "year_to": 2026,
            "research_goals": ["比较方法", "评估复现"],
            "search_queries": ["smoke detection", "烟雾检测"],
            "constraints": ["仅限模拟数据"],
        },
        now_year=2026,
    )
    dumped = plan.model_dump()
    for field in (
        "research_question",
        "topic",
        "year_from",
        "year_to",
        "research_goals",
        "search_queries",
        "constraints",
    ):
        assert field in dumped
    assert plan.year_from == 2024
    assert plan.year_to == 2026


def test_empty_plan_is_rejected_instead_of_fabricated():
    with pytest.raises(PlanValidationError):
        build_plan({}, now_year=2026)


def test_plan_falls_back_to_user_query_when_question_missing():
    plan = build_plan(
        {"topic": "烟雾检测", "year_from": 2024, "year_to": 2026},
        now_year=2026,
        fallback_question="请分析烟雾检测研究",
    )
    assert plan.research_question == "请分析烟雾检测研究"


def test_reversed_years_are_swapped():
    plan = build_plan(
        {
            "research_question": "研究问题",
            "topic": "主题",
            "year_from": 2026,
            "year_to": 2024,
        },
        now_year=2026,
    )
    assert (plan.year_from, plan.year_to) == (2024, 2026)


def test_invalid_years_fall_back_to_recent_window():
    plan = build_plan(
        {
            "research_question": "研究问题",
            "topic": "主题",
            "year_from": "not-a-year",
            "year_to": 1800,
        },
        now_year=2026,
    )
    assert (plan.year_from, plan.year_to) == (2024, 2026)


def test_out_of_range_years_are_rejected_by_schema():
    with pytest.raises(ValidationError):
        ResearchPlan(
            research_question="q",
            topic="t",
            year_from=1800,
            year_to=2026,
        )


def test_missing_lists_get_defaults():
    plan = build_plan(
        {
            "research_question": "研究问题",
            "topic": "主题",
            "year_from": 2024,
            "year_to": 2026,
        },
        now_year=2026,
    )
    assert plan.research_goals
    assert plan.search_queries == ["主题"]


def test_paper_rejects_out_of_range_year():
    with pytest.raises(ValidationError):
        Paper(paper_id="p1", title="t", year=1800)
