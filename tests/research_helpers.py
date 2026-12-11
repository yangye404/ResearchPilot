"""研究相关工作流测试的共享替身（不参与生产代码）。"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from researchpilot.agents.model import ModelRequest, ModelResponse
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.llm.types import ChatResult, ToolCall

Hook = Callable[[ModelRequest], "dict[str, Any] | BaseException | None"]


class HookedModel:
    """在离线确定性模型之上，按角色注入覆盖结果或异常。"""

    def __init__(
        self,
        hooks: dict[str, Hook] | None = None,
        *,
        fail_roles: dict[str, BaseException] | None = None,
    ) -> None:
        self._inner = OfflineResearchModel()
        self.hooks = hooks or {}
        self.fail_roles = fail_roles or {}
        self.requests: list[ModelRequest] = []

    async def generate(self, request: ModelRequest) -> ModelResponse:
        self.requests.append(request)
        role = str(request.role)
        if role in self.fail_roles:
            raise self.fail_roles[role]
        hook = self.hooks.get(role)
        if hook is not None:
            result = hook(request)
            if isinstance(result, BaseException):
                raise result
            if result is not None:
                return ModelResponse(data=result, raw_text=json.dumps(result, ensure_ascii=False))
        return await self._inner.generate(request)


class ScriptedChatModel:
    """按顺序返回预设 ``ChatResult``，用于测试工具调用循环。"""

    def __init__(self, responses: list[ChatResult | BaseException]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self._index = 0

    async def chat(self, messages, **kwargs) -> ChatResult:
        self.calls.append({"messages": list(messages), **kwargs})
        item = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        if isinstance(item, BaseException):
            raise item
        return item


def text_result(content: str) -> ChatResult:
    return ChatResult(content=content, finish_reason="stop", model="test")


def tool_result(calls: list[ToolCall], content: str = "") -> ChatResult:
    return ChatResult(
        content=content,
        tool_calls=list(calls),
        finish_reason="tool_calls",
        model="test",
    )


def rework_verifier(request: ModelRequest) -> dict[str, Any]:
    """始终返回一个需要返工的高危问题，用于验证返工上限。"""
    papers = request.payload.get("papers") or []
    paper_id = papers[0]["paper_id"] if papers else None
    return {
        "passed": False,
        "issues": [
            {
                "issue_type": "analysis_unsupported_numeric_claim",
                "paper_id": paper_id,
                "description": "测试注入：需要返工的证据缺口",
                "severity": "high",
                "requires_rework": True,
            }
        ],
        "unsupported_claims": ["测试注入"],
        "missing_evidence": ["测试注入"],
        "retry_recommended": True,
        "verification_summary": "测试注入的核验失败",
        "scope": "abstract_only",
        "reviewed_paper_ids": [paper["paper_id"] for paper in papers],
    }
