"""离线替身 Provider。

用途：让“配置解析 → Provider 组装 → 服务调用 → 测试”这条链路在
**没有网络、没有 API Key** 的环境下也能完整跑通（本地联调与 CI）。

它返回的是确定性结果，**不代表任何真实模型的能力**；因此 ``capabilities`` 与
健康检查报告都显式标注 ``synthetic`` / ``offline``，避免被误当成证据。
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from researchpilot.llm.provider import LLMProvider, ProviderCapabilities
from researchpilot.llm.types import (
    ChatMessage,
    ChatResult,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)


class EchoProvider(LLMProvider):
    dialect = "echo"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_streaming=False,
            supports_json_mode=False,
            source="synthetic（离线替身，非真实模型）",
        )

    @property
    def is_offline(self) -> bool:
        return True

    async def fetch_models(self) -> list[str]:
        return [self.config.model]

    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        last_user = next(
            (m for m in reversed(list(messages)) if m.role is Role.USER),
            None,
        )
        content = last_user.content if last_user else ""

        if tools and self._should_call_tool(content, tool_choice):
            spec = tools[0]
            call = ToolCall(
                id="echo-call-1",
                name=spec.name,
                arguments=json.dumps({"query": content}, ensure_ascii=False),
            )
            return ChatResult(
                content="",
                tool_calls=[call],
                finish_reason="tool_calls",
                model=self.config.model,
                usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            )

        return ChatResult(
            content=f"echo: {content}",
            finish_reason="stop",
            model=self.config.model,
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )

    @staticmethod
    def _should_call_tool(content: str, tool_choice: str | dict | None) -> bool:
        if tool_choice == "none":
            return False
        if isinstance(tool_choice, dict):
            return True
        return "tool" in content.lower() or "工具" in content
