"""模型调用服务。

这一层是上层（未来的 Agent 编排）唯一需要认识的入口，它负责：

* 组装 / 持有 Provider（可注入 test double）；
* 健康检查：确认 Base URL、认证与模型名是否真的可用；
* 工具调用能力探测：**用真实响应取证**，而不是复述供应商文档；
* 统一生命周期与异常出口。

本阶段刻意不包含 Agent / 规划 / 检索逻辑。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from researchpilot.config import ResolvedLLMConfig, Settings
from researchpilot.errors import CapabilityNotSupportedError, ProviderError
from researchpilot.llm.provider import LLMProvider, ProviderCapabilities
from researchpilot.llm.registry import build_provider
from researchpilot.llm.types import ChatMessage, ChatResult, ToolSpec

logger = logging.getLogger(__name__)

ProbeStatus = Literal["supported", "unsupported", "inconclusive"]


@dataclass(slots=True)
class HealthReport:
    """健康检查结果。"""

    ok: bool
    provider: str
    dialect: str
    model: str
    base_url: str | None
    latency_ms: float | None = None
    model_available: bool | None = None
    synthetic: bool = False
    detail: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "dialect": self.dialect,
            "model": self.model,
            "base_url": self.base_url,
            "latency_ms": None if self.latency_ms is None else round(self.latency_ms, 1),
            "model_available": self.model_available,
            "synthetic": self.synthetic,
            "detail": self.detail,
            "error": self.error,
        }


@dataclass(slots=True)
class ToolCallingProbe:
    """工具调用能力探测结果。

    ``status`` 三态是刻意的：网络故障或鉴权失败时**不能**判定为“不支持”，
    只能标记为 ``inconclusive``，否则会伪造出一个错误结论。
    """

    status: ProbeStatus
    supported: bool | None
    provider: str
    model: str
    evidence: str
    synthetic: bool = False
    finish_reason: str | None = None
    raw_tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "supported": self.supported,
            "provider": self.provider,
            "model": self.model,
            "synthetic": self.synthetic,
            "finish_reason": self.finish_reason,
            "evidence": self.evidence,
            "raw_tool_calls": self.raw_tool_calls,
        }


PROBE_TOOL = ToolSpec(
    name="get_weather",
    description="Get the current weather for a given city.",
    parameters={
        "type": "object",
        "properties": {"city": {"type": "string", "description": "The city name, e.g. Shanghai"}},
        "required": ["city"],
    },
)

PROBE_PROMPT = (
    "What is the current weather in Shanghai? You must answer by calling the get_weather tool."
)


class ModelService:
    """对 Provider 的门面，附带健康检查与能力探测。"""

    def __init__(
        self,
        config: ResolvedLLMConfig,
        *,
        provider: LLMProvider | None = None,
        client: httpx.AsyncClient | None = None,
        retry_base_delay_s: float | None = None,
    ) -> None:
        self.config = config
        self._owns_provider = provider is None
        self.provider = provider or build_provider(
            config, client=client, retry_base_delay_s=retry_base_delay_s
        )

    # ------------------------------------------------------------------
    # 构造与生命周期
    # ------------------------------------------------------------------
    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        *,
        client: httpx.AsyncClient | None = None,
        retry_base_delay_s: float | None = None,
    ) -> ModelService:
        return cls(
            settings.resolve(),
            client=client,
            retry_base_delay_s=retry_base_delay_s,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self.provider.capabilities

    async def aclose(self) -> None:
        if self._owns_provider:
            await self.provider.aclose()

    async def __aenter__(self) -> ModelService:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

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
        return await self.provider.chat(
            messages,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    async def complete(self, prompt: str, *, system: str | None = None, **kwargs: Any):
        """单轮便捷入口。"""
        messages: list[ChatMessage] = []
        if system:
            messages.append(ChatMessage.system(system))
        messages.append(ChatMessage.user(prompt))
        return await self.chat(messages, **kwargs)

    # ------------------------------------------------------------------
    # 健康检查
    # ------------------------------------------------------------------
    async def health_check(self) -> HealthReport:
        """检查端点可达性与模型可见性。

        优先走 ``GET /models``（不消耗生成额度）；若该端点不可用，
        退化为一次 1-token 的最小对话以验证鉴权与模型名。
        """
        started = time.perf_counter()
        base = HealthReport(
            ok=False,
            provider=self.config.provider,
            dialect=self.config.dialect,
            model=self.config.model,
            base_url=self.config.base_url,
            synthetic=self.provider.is_offline,
        )

        try:
            models = await self.provider.fetch_models()
        except ProviderError as exc:
            if self._should_fall_back_to_minimal_chat(exc):
                logger.debug("端点不支持 /models，退化为最小对话探活：%s", exc)
                return await self._health_via_minimal_chat(base, started)
            base.latency_ms = (time.perf_counter() - started) * 1000
            base.error = str(exc)
            base.detail = "无法获取模型列表，健康检查失败。"
            return base

        base.latency_ms = (time.perf_counter() - started) * 1000
        base.ok = True
        base.model_available = self.config.model in models
        if base.synthetic:
            base.detail = "离线替身 provider，未进行任何网络调用。"
        elif base.model_available:
            base.detail = (
                f"端点可用，已列出 {len(models)} 个模型，目标模型 {self.config.model!r} 存在。"
            )
        else:
            base.detail = (
                f"端点与鉴权可用，已列出 {len(models)} 个模型，"
                f"但未包含目标模型 {self.config.model!r}，调用时可能失败。"
            )
        return base

    async def _health_via_minimal_chat(self, report: HealthReport, started: float) -> HealthReport:
        try:
            await self.provider.chat(
                [ChatMessage.user("ping")],
                temperature=0.0,
                max_tokens=1,
            )
        except ProviderError as exc:
            report.latency_ms = (time.perf_counter() - started) * 1000
            report.error = str(exc)
            report.detail = "最小对话探活失败。"
            return report

        report.latency_ms = (time.perf_counter() - started) * 1000
        report.ok = True
        report.detail = "供应商不支持 /models，已通过最小对话（max_tokens=1）确认可用。"
        return report

    @staticmethod
    def _should_fall_back_to_minimal_chat(exc: ProviderError) -> bool:
        """``/models`` 不存在或未实现时，允许退化到最小对话探活。

        认证失败（401/403）不退化：那说明配置本身有问题，掩盖它只会误导排查。
        """
        if isinstance(exc, CapabilityNotSupportedError):
            return True
        return exc.status_code in {404, 405, 501}

    # ------------------------------------------------------------------
    # 工具调用能力探测
    # ------------------------------------------------------------------
    async def probe_tool_calling(self, *, tool: ToolSpec | None = None) -> ToolCallingProbe:
        """实测模型是否支持工具调用协议。

        判定逻辑完全基于真实响应：

        * 返回了对应工具的 ``tool_calls`` → 支持；
        * 供应商以 400 明确拒绝 ``tools`` 参数 → 不支持；
        * 返回纯文本 → 不支持（模型忽略了工具）；证据里带上文本片段；
        * 鉴权/网络失败 → ``inconclusive``，不下结论。
        """
        probe_tool = tool or PROBE_TOOL
        try:
            result = await self.chat(
                [ChatMessage.user(PROBE_PROMPT)],
                tools=[probe_tool],
                tool_choice="auto",
                temperature=0.0,
                max_tokens=256,
            )
        except CapabilityNotSupportedError as exc:
            return self._probe(
                status="unsupported",
                supported=False,
                evidence=f"供应商拒绝 tools 参数：{exc}",
            )
        except ProviderError as exc:
            return self._probe(
                status="inconclusive",
                supported=None,
                evidence=f"调用未能完成，无法判定能力（{type(exc).__name__}: {exc}）",
            )

        raw_calls = [call.to_openai() for call in result.tool_calls]
        if any(call.name == probe_tool.name for call in result.tool_calls):
            return self._probe(
                status="supported",
                supported=True,
                evidence=(
                    f"模型返回了 {probe_tool.name} 的 tool_call，"
                    f"finish_reason={result.finish_reason!r}。"
                ),
                finish_reason=result.finish_reason,
                raw_tool_calls=raw_calls,
            )
        if result.tool_calls:
            other = ", ".join(call.name or "<unnamed>" for call in result.tool_calls)
            return self._probe(
                status="supported",
                supported=True,
                evidence=(
                    f"模型返回了 tool_calls（名称：{other}），但未使用 {probe_tool.name}；"
                    "仍可判定其支持工具调用协议。"
                ),
                finish_reason=result.finish_reason,
                raw_tool_calls=raw_calls,
            )

        return self._probe(
            status="unsupported",
            supported=False,
            evidence=(
                "模型未返回任何 tool_calls，而是直接返回文本"
                f"（finish_reason={result.finish_reason!r}）："
                f"{self._preview(result.content)}"
            ),
            finish_reason=result.finish_reason,
        )

    def _probe(
        self,
        *,
        status: ProbeStatus,
        supported: bool | None,
        evidence: str,
        finish_reason: str | None = None,
        raw_tool_calls: list[dict[str, Any]] | None = None,
    ) -> ToolCallingProbe:
        return ToolCallingProbe(
            status=status,
            supported=supported,
            provider=self.config.provider,
            model=self.config.model,
            evidence=evidence,
            synthetic=self.provider.is_offline,
            finish_reason=finish_reason,
            raw_tool_calls=raw_tool_calls or [],
        )

    @staticmethod
    def _preview(text: str, limit: int = 200) -> str:
        text = (text or "").strip().replace("\n", " ")
        return text if len(text) <= limit else f"{text[:limit]}…"


async def run_health_check(config: ResolvedLLMConfig) -> HealthReport:
    """一次性健康检查的便捷包装。"""
    async with ModelService(config) as service:
        return await service.health_check()


async def run_tool_calling_probe(config: ResolvedLLMConfig) -> ToolCallingProbe:
    """一次性工具调用能力探测的便捷包装。"""
    async with ModelService(config) as service:
        return await service.probe_tool_calling()


__all__ = [
    "HealthReport",
    "ModelService",
    "ToolCallingProbe",
    "run_health_check",
    "run_tool_calling_probe",
]
