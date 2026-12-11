"""Provider 抽象接口。

设计动机：

* **可替换**：上层只依赖 ``LLMProvider`` 契约与 ``llm.types`` 里的领域类型，
  新增供应商 = 新增一个 ``dialect`` 实现 + 在 ``registry`` 注册，不改动调用方。
* **依赖可注入**：Provider 接受外部传入的 ``httpx.AsyncClient``。
  测试用 ``httpx.MockTransport`` 注入假网络，因此**没有真实 API Key 也能跑全部单测**。
* **谁创建谁关闭**：``_owns_client`` 标记客户端归属，避免关闭调用方共享的连接池。
* **能力声明与实测分离**：``capabilities`` 是声明式提示（可能来自供应商文档），
  真实是否支持工具调用必须由 ``ModelService.probe_tool_calling()`` 实测，
  不允许用声明冒充事实。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import httpx

from researchpilot.config import ResolvedLLMConfig
from researchpilot.llm.types import ChatMessage, ChatResult, ToolSpec


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """供应商/模型的能力声明。

    ``source`` 说明这些布尔值的来源，避免把“文档声明”误读成“已验证”。
    """

    supports_tools: bool | None
    supports_parallel_tool_calls: bool | None = None
    supports_streaming: bool = False
    supports_json_mode: bool = False
    source: str = "declared"


def build_timeout(config: ResolvedLLMConfig) -> httpx.Timeout:
    """把配置中的超时映射为 httpx 的分阶段超时。"""
    return httpx.Timeout(
        connect=config.connect_timeout_s,
        read=config.timeout_s,
        write=config.timeout_s,
        pool=config.connect_timeout_s,
    )


class LLMProvider(ABC):
    """模型供应商的最小契约。"""

    #: 线上协议方言标识，用于注册表分发。
    dialect: ClassVar[str] = "base"

    def __init__(
        self,
        config: ResolvedLLMConfig,
        *,
        client: httpx.AsyncClient | None = None,
        retry_base_delay_s: float | None = None,
    ) -> None:
        self.config = config
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=build_timeout(config),
            headers=self.default_headers(),
        )
        # 退避基数可注入：单元测试里设为 0，避免真实等待。
        self._retry_base_delay_s = (
            0.5 if retry_base_delay_s is None else max(0.0, retry_base_delay_s)
        )

    # ------------------------------------------------------------------
    # 契约
    # ------------------------------------------------------------------
    @property
    @abstractmethod
    def capabilities(self) -> ProviderCapabilities:
        """本 Provider 的能力声明。"""

    @abstractmethod
    async def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        tools: Sequence[ToolSpec] | None = None,
        tool_choice: str | dict | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> ChatResult:
        """执行一次对话补全。"""

    # ------------------------------------------------------------------
    # 可选能力，默认不实现
    # ------------------------------------------------------------------
    async def fetch_models(self) -> list[str]:
        """列出可用模型；不支持时抛 ``CapabilityNotSupportedError``。"""
        from researchpilot.errors import CapabilityNotSupportedError

        raise CapabilityNotSupportedError(f"{self.dialect} provider 未实现 fetch_models")

    @property
    def is_offline(self) -> bool:
        """是否为不联网的替身实现（用于健康检查报告标注）。"""
        return False

    def default_headers(self) -> dict[str, str]:
        return {"Content-Type": "application/json", "Accept": "application/json"}

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    async def aclose(self) -> None:
        """只关闭自己创建的客户端；外部注入的客户端由调用方负责。"""
        if self._owns_client and not self._client.is_closed:
            await self._client.aclose()

    async def __aenter__(self) -> LLMProvider:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()
