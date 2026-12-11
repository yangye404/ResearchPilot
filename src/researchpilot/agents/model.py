"""Agent 与现有 ``ModelService`` 之间的薄适配层。

为什么需要这一层：

* 现有 Provider 返回 ``ChatResult``，而 Agent 需要的是**校验过的 JSON 对象**；
* 需要统一做 JSON 提取、错误归类、调用预算与用量统计；
* 需要一个可替换的 ``ResearchModel`` 协议，让离线测试不触碰真实网络。

这里没有重写任何 Provider 逻辑，只是在其之上加了一层很薄的转换。
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from researchpilot.errors import ResearchPilotError
from researchpilot.llm.service import ModelService
from researchpilot.llm.types import ChatMessage


class AgentError(ResearchPilotError):
    """Agent 层错误基类（区别于供应商请求错误）。"""


class ModelOutputError(AgentError):
    """模型输出无法解析成期望的 JSON 对象。"""


class BudgetExceededError(AgentError):
    """工作流的模型调用预算已用尽。"""


class AgentRole(StrEnum):
    PLANNER = "planner"
    ANALYZER = "analyzer"
    REPRODUCTION = "reproduction"
    VERIFIER = "verifier"


@dataclass(frozen=True, slots=True)
class ModelRequest:
    """一次结构化模型调用的输入。"""

    role: AgentRole
    instruction: str
    payload: Mapping[str, Any]
    response_schema: str
    temperature: float = 0.0
    max_tokens: int = 1200


@dataclass(slots=True)
class ModelResponse:
    """结构化模型调用的输出。"""

    data: dict[str, Any]
    raw_text: str = field(default="", repr=False)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_ms: float = 0.0


class ResearchModel(Protocol):
    """可替换的模型协议（真实实现与离线替身都满足它）。"""

    async def generate(self, request: ModelRequest) -> ModelResponse:
        """按请求返回结构化数据。"""


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """从模型输出里提取第一个 JSON 对象。

    兼容三种常见形态：纯 JSON、带 json 标记的代码块、以及 JSON 前后夹带说明文字。
    """
    if not text or not text.strip():
        raise ModelOutputError("模型返回空内容")

    candidates: list[str] = []
    fenced = _FENCE.search(text)
    if fenced:
        candidates.append(fenced.group(1).strip())
    candidates.append(text.strip())
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    preview = text.strip().replace("\n", " ")[:200]
    raise ModelOutputError(f"模型输出不是合法 JSON 对象：{preview}")


class ServiceResearchModel:
    """把 ``ModelService`` 适配成 ``ResearchModel``。"""

    def __init__(self, service: ModelService) -> None:
        self._service = service

    async def generate(self, request: ModelRequest) -> ModelResponse:
        user_prompt = (
            "Return exactly one JSON object and nothing else.\n\n"
            f"Required JSON shape:\n{request.response_schema}\n\n"
            "Input data (JSON):\n"
            f"{json.dumps(request.payload, ensure_ascii=False, default=str)}"
        )
        messages = [
            ChatMessage.system(request.instruction),
            ChatMessage.user(user_prompt),
        ]
        started = time.perf_counter()
        result = await self._service.chat(
            messages, temperature=request.temperature, max_tokens=request.max_tokens
        )
        latency_ms = (time.perf_counter() - started) * 1000
        if result.finish_reason == "length":
            raise ModelOutputError(
                "模型输出因 max_tokens 上限被截断，无法形成完整 JSON；"
                f"当前上限 {request.max_tokens}"
            )
        data = extract_json_object(result.content)
        return ModelResponse(
            data=data,
            raw_text=result.content,
            prompt_tokens=result.usage.prompt_tokens,
            completion_tokens=result.usage.completion_tokens,
            latency_ms=latency_ms,
        )


@dataclass(slots=True)
class ModelStats:
    """工作流级别的模型调用统计。

    只有当供应商真的返回 usage 时才累计 token，绝不估算。
    """

    calls: int = 0
    failed_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    calls_with_usage: int = 0
    total_latency_ms: float = 0.0
    per_role: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "failed_calls": self.failed_calls,
            "prompt_tokens": self.prompt_tokens if self.calls_with_usage else None,
            "completion_tokens": self.completion_tokens if self.calls_with_usage else None,
            "calls_with_usage": self.calls_with_usage,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "per_role": dict(self.per_role),
        }


class ModelGateway:
    """带预算与计量的模型门面。"""

    def __init__(self, model: ResearchModel, *, max_calls: int = 24) -> None:
        if max_calls < 1:
            raise ValueError("max_calls 必须大于 0")
        self._model = model
        self.max_calls = max_calls
        self.stats = ModelStats()

    @property
    def calls(self) -> int:
        return self.stats.calls

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.stats.calls)

    async def generate(self, request: ModelRequest) -> ModelResponse:
        if self.stats.calls >= self.max_calls:
            raise BudgetExceededError(f"模型调用预算已用尽（上限 {self.max_calls} 次）")
        self.stats.calls += 1
        role = str(request.role)
        self.stats.per_role[role] = self.stats.per_role.get(role, 0) + 1
        started = time.perf_counter()
        try:
            response = await self._model.generate(request)
        except Exception:
            self.stats.failed_calls += 1
            self.stats.total_latency_ms += (time.perf_counter() - started) * 1000
            raise
        self.stats.total_latency_ms += (time.perf_counter() - started) * 1000
        if response.prompt_tokens is not None or response.completion_tokens is not None:
            self.stats.calls_with_usage += 1
            self.stats.prompt_tokens += response.prompt_tokens or 0
            self.stats.completion_tokens += response.completion_tokens or 0
        return response
