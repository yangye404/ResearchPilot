"""OpenAI 兼容方言 Provider。

绝大多数国内外供应商（OpenAI、DeepSeek、通义百炼、Moonshot、智谱、
OpenRouter、SiliconFlow、Ollama、vLLM…）都提供 ``/chat/completions`` 形态的
HTTP 接口，因此这里用**一个方言实现 + 多个预设**来覆盖它们，
而不是为每家写一份高度重复的适配代码。

这里刻意直接使用 ``httpx`` 而不是官方 SDK：

* 依赖更少，升级不受 SDK 大版本影响；
* ``httpx.MockTransport`` 可以完全替换传输层，使单测无需网络与密钥；
* 请求/响应结构显式可见，便于后续为“工具调用协议探测”取证。
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Sequence
from typing import Any

import httpx

from researchpilot.errors import (
    CapabilityNotSupportedError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from researchpilot.llm.provider import LLMProvider, ProviderCapabilities
from researchpilot.llm.types import ChatMessage, ChatResult, ToolCall, ToolSpec, Usage

logger = logging.getLogger(__name__)

_BODY_PREVIEW_CHARS = 400
_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})

# 供应商以 400 拒绝 tools 字段时常见的措辞，用于区分“能力不支持”和“参数写错”。
_TOOLS_UNSUPPORTED_HINTS = (
    "tool",
    "function_call",
    "function calling",
    "unsupported",
    "not support",
    "不支持",
)


def _preview(text: str, limit: int = _BODY_PREVIEW_CHARS) -> str:
    """截断响应体，避免把整段内容塞进日志/异常。"""
    text = text.strip()
    return text if len(text) <= limit else f"{text[:limit]}…(truncated)"


class OpenAICompatibleProvider(LLMProvider):
    dialect = "openai_compatible"

    @property
    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_tools=self.config.documented_supports_tools,
            supports_parallel_tool_calls=self.config.documented_supports_parallel_tool_calls,
            supports_streaming=False,
            supports_json_mode=False,
            source="declared（来自供应商文档声明，需 probe-tools 实测）",
        )

    # ------------------------------------------------------------------
    # URL 与请求头
    # ------------------------------------------------------------------
    def default_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _endpoint(self, suffix: str) -> str:
        if not self.config.base_url:
            raise ProviderError(f"{self.config.provider}: 未配置 base_url，无法拼接 {suffix}")
        base = self.config.base_url.rstrip("/")
        if base.endswith(suffix):
            return base
        return f"{base}{suffix}"

    # ------------------------------------------------------------------
    # 调用
    # ------------------------------------------------------------------
    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": [message.to_openai() for message in messages],
            "temperature": (self.config.temperature if temperature is None else temperature),
            "stream": False,
        }
        effective_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens
        if effective_max_tokens is not None:
            payload["max_tokens"] = effective_max_tokens
        if tools:
            payload["tools"] = [tool.to_openai() for tool in tools]
            payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"

        data = await self._request_json("POST", self._endpoint("/chat/completions"), payload)
        return self._parse_chat_result(data)

    async def fetch_models(self) -> list[str]:
        data = await self._request_json("GET", self._endpoint("/models"))
        entries = data.get("data")
        if not isinstance(entries, list):
            raise ProviderResponseError(f"{self.config.provider}: /models 响应缺少 data 数组")
        return [str(item.get("id")) for item in entries if isinstance(item, dict)]

    # ------------------------------------------------------------------
    # 传输层：超时、重试与错误归类
    # ------------------------------------------------------------------
    async def _request_json(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        attempts = self.config.max_retries + 1
        last_error: Exception | None = None

        for attempt in range(attempts):
            try:
                # 认证头按请求显式携带：外部注入的共享连接池不会带上我们的默认头，
                # 若只在客户端级别设置，注入 client 时就会静默丢掉 Authorization。
                response = await self._client.request(
                    method, url, json=payload, headers=self.default_headers()
                )
            except httpx.TimeoutException as exc:
                last_error = ProviderTimeoutError(
                    f"{self.config.provider}: 请求 {url} 超时（{type(exc).__name__}）"
                )
            except httpx.HTTPError as exc:
                last_error = ProviderError(f"{self.config.provider}: 网络错误 {exc!r}")
            else:
                if response.status_code < 400:
                    try:
                        return response.json()
                    except ValueError as exc:
                        raise ProviderResponseError(
                            f"{self.config.provider}: 响应不是合法 JSON：{_preview(response.text)}"
                        ) from exc

                error = self._classify_error(response, payload)
                if not self._is_retryable(response, error):
                    raise error
                last_error = error

            if attempt < attempts - 1:
                delay = self._backoff_delay(attempt)
                logger.debug(
                    "provider=%s 第 %d 次调用失败，%.2fs 后重试：%s",
                    self.config.provider,
                    attempt + 1,
                    delay,
                    last_error,
                )
                if delay > 0:
                    await asyncio.sleep(delay)

        assert last_error is not None  # attempts >= 1 且循环内必然赋值
        raise last_error

    def _classify_error(self, response: httpx.Response, payload: dict | None) -> Exception:
        body = _preview(response.text)
        status = response.status_code
        context = f"HTTP {status} {self.config.provider}: {body}"

        if status in (401, 403):
            return ProviderAuthError(
                f"{context}（认证失败：请检查 API Key 与 Base URL，重试无意义）",
                status_code=status,
            )
        if status == 429:
            return ProviderRateLimitError(context, status_code=status)
        if status >= 500:
            return ProviderError(context, status_code=status)
        if (
            status == 400
            and payload
            and "tools" in payload
            and any(hint in body.lower() for hint in _TOOLS_UNSUPPORTED_HINTS)
        ):
            return CapabilityNotSupportedError(
                f"{context}（模型 {self.config.model} 似乎不接受 tools 参数）",
                status_code=status,
            )
        return ProviderResponseError(context, status_code=status)

    @staticmethod
    def _is_retryable(response: httpx.Response, error: Exception) -> bool:
        if isinstance(error, (ProviderAuthError, CapabilityNotSupportedError)):
            return False
        return response.status_code in _RETRYABLE_STATUS

    def _backoff_delay(self, attempt: int) -> float:
        if self._retry_base_delay_s <= 0:
            return 0.0
        base = self._retry_base_delay_s * (2**attempt)
        return min(8.0, base) + random.uniform(0, self._retry_base_delay_s / 2)

    # ------------------------------------------------------------------
    # 响应归一化
    # ------------------------------------------------------------------
    def _parse_chat_result(self, data: dict[str, Any]) -> ChatResult:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderResponseError(
                f"{self.config.provider}: 响应缺少 choices：{_preview(str(data))}"
            )

        choice = choices[0] or {}
        message = choice.get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            # 少数网关返回 content 分段数组，这里只保留文本片段。
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )

        raw_calls = message.get("tool_calls") or []
        tool_calls = [ToolCall.from_openai(item) for item in raw_calls if isinstance(item, dict)]

        return ChatResult(
            content=content if isinstance(content, str) else "",
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model") or self.config.model,
            usage=Usage.from_openai(data.get("usage")),
            raw=data,
        )
