"""Research Planner：把自由文本请求转成受约束的研究计划。"""

from __future__ import annotations

import re
from typing import Any

from pydantic import ValidationError

from researchpilot.agents.model import AgentError, AgentRole, ModelGateway, ModelRequest
from researchpilot.retrieval import MAX_QUERIES, normalize_queries
from researchpilot.schemas import ResearchPlan

PLAN_SCHEMA = """{
  "research_question": "string, the user's question restated precisely",
  "topic": "string, short topic label",
  "year_from": "integer 1900-2100",
  "year_to": "integer 1900-2100, >= year_from",
  "research_goals": ["string, 1-8 items"],
  "search_queries": ["string, 1-10 retrieval queries"],
  "constraints": ["string, 0-10 items"]
}"""

PLANNER_INSTRUCTION = (
    "You are the research planner of a literature-review assistant. "
    "Parse the user's request into a structured plan. "
    "Infer the year range only when the user implies it; otherwise use a sensible recent window. "
    "Produce retrieval queries that would find relevant papers. "
    "Do not invent constraints the user did not imply."
)

_YEAR = re.compile(r"(?:19|20)\d{2}")
_LEAD_PREFIXES = ("请帮我", "请", "帮我", "麻烦", "分析", "研究", "调研", "评估")


class PlanValidationError(AgentError):
    """模型给出的研究计划无法被可靠修复。"""


def _clean_text(value: Any, *, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:limit]


def _clean_list(value: Any, *, limit: int, item_limit: int = 200) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        return []
    cleaned: list[str] = []
    for item in value:
        text = _clean_text(item, limit=item_limit)
        if text and text not in cleaned:
            cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned


def _coerce_year(value: Any, *, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        candidate = value
    elif isinstance(value, str):
        match = _YEAR.search(value)
        if match is None:
            return default
        candidate = int(match.group())
    else:
        return default
    if not 1900 <= candidate <= 2100:
        return default
    return candidate


def _fallback_topic(question: str, *, limit: int = 40) -> str:
    text = question.strip()
    for prefix in _LEAD_PREFIXES:
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix) :].strip()
    text = re.split(r"[，,。;；]", text)[0].strip()
    return (text or question.strip())[:limit]


def build_plan(raw: dict[str, Any], *, now_year: int, fallback_question: str = "") -> ResearchPlan:
    """把模型原始输出修复/校验成 ``ResearchPlan``。

    只做有限修复：去空白、截断、去重、年份纠偏、空列表补默认值。
    关键字段（研究问题/主题）无法恢复时抛 ``PlanValidationError``，
    不会用一个编造的计划继续往下跑。
    """
    question = _clean_text(raw.get("research_question"), limit=1000)
    if not question:
        question = _clean_text(fallback_question, limit=1000)
    topic = _clean_text(raw.get("topic"), limit=200)
    if not topic and question:
        topic = _fallback_topic(question)
    if not question or not topic:
        raise PlanValidationError("缺少可用的 research_question 或 topic，无法生成研究计划")

    year_from = _coerce_year(raw.get("year_from"), default=now_year - 2)
    year_to = _coerce_year(raw.get("year_to"), default=now_year)
    if year_from > year_to:
        year_from, year_to = year_to, year_from

    goals = _clean_list(raw.get("research_goals"), limit=8)
    queries = normalize_queries(
        _clean_list(raw.get("search_queries"), limit=10), topic=topic, limit=MAX_QUERIES
    )
    constraints = _clean_list(raw.get("constraints"), limit=10)

    if not goals:
        goals = [question[:200]]
    if not queries:
        queries = [topic]

    try:
        return ResearchPlan(
            research_question=question,
            topic=topic,
            year_from=year_from,
            year_to=year_to,
            research_goals=goals,
            search_queries=queries,
            constraints=constraints,
        )
    except ValidationError as exc:
        raise PlanValidationError(f"研究计划字段校验失败：{exc.errors()[:3]}") from exc


class ResearchPlanner:
    """研究规划 Agent。"""

    def __init__(self, gateway: ModelGateway) -> None:
        self._gateway = gateway

    async def plan(self, user_query: str, *, now_year: int) -> ResearchPlan:
        response = await self._gateway.generate(
            ModelRequest(
                role=AgentRole.PLANNER,
                instruction=PLANNER_INSTRUCTION,
                payload={"user_query": user_query, "current_year": now_year},
                response_schema=PLAN_SCHEMA,
                max_tokens=800,
            )
        )
        return build_plan(response.data, now_year=now_year, fallback_question=user_query)
