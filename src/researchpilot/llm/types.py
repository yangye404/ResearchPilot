"""模型调用层的领域类型。

这里刻意使用 **不依赖任何 SDK 的数据类** 来描述请求与响应，
目的是让上层（未来的 Agent 编排、检索、评测）不绑定到某个供应商的线上格式：
供应商方言的差异只在 ``llm/<dialect>.py`` 内部处理。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(slots=True)
class ToolCall:
    """模型请求调用某个工具。

    ``arguments`` 保持为**原始字符串**：部分供应商返回的 JSON 可能不合法，
    在解析失败时保留原文更利于定位问题，因此不做强制反序列化。
    """

    id: str
    name: str
    arguments: str = "{}"

    @classmethod
    def from_openai(cls, payload: Mapping[str, Any]) -> ToolCall:
        function = payload.get("function") or {}
        raw_arguments = function.get("arguments")
        if isinstance(raw_arguments, Mapping):
            raw_arguments = json.dumps(raw_arguments, ensure_ascii=False)
        if raw_arguments is None:
            raw_arguments = "{}"
        return cls(
            id=str(payload.get("id") or ""),
            name=str(function.get("name") or ""),
            arguments=str(raw_arguments),
        )

    def to_openai(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }

    def parsed_arguments(self) -> dict[str, Any]:
        """尽力解析参数；失败时返回空字典而不是抛异常。"""
        try:
            parsed = json.loads(self.arguments or "{}")
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}


@dataclass(slots=True)
class ToolSpec:
    """暴露给模型的工具声明（JSON Schema 描述参数）。"""

    name: str
    description: str = ""
    parameters: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})

    def to_openai(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ChatMessage:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    @classmethod
    def system(cls, content: str) -> ChatMessage:
        return cls(role=Role.SYSTEM, content=content)

    @classmethod
    def user(cls, content: str) -> ChatMessage:
        return cls(role=Role.USER, content=content)

    @classmethod
    def assistant(cls, content: str = "", tool_calls: Sequence[ToolCall] | None = None):
        return cls(role=Role.ASSISTANT, content=content, tool_calls=list(tool_calls or []))

    @classmethod
    def tool(cls, content: str, tool_call_id: str, name: str | None = None) -> ChatMessage:
        return cls(role=Role.TOOL, content=content, tool_call_id=tool_call_id, name=name)

    def to_openai(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": str(self.role), "content": self.content}
        if self.name:
            payload["name"] = self.name
        if self.tool_call_id:
            payload["tool_call_id"] = self.tool_call_id
        if self.tool_calls:
            payload["tool_calls"] = [call.to_openai() for call in self.tool_calls]
        return payload


@dataclass(slots=True)
class Usage:
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_openai(cls, payload: Mapping[str, Any] | None) -> Usage:
        payload = payload or {}
        return cls(
            prompt_tokens=payload.get("prompt_tokens"),
            completion_tokens=payload.get("completion_tokens"),
            total_tokens=payload.get("total_tokens"),
        )


@dataclass(slots=True)
class ChatResult:
    """一次模型调用的归一化结果。"""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    usage: Usage = field(default_factory=Usage)
    raw: Mapping[str, Any] | None = field(default=None, repr=False)

    @property
    def has_tool_calls(self) -> bool:
        return bool(self.tool_calls)
