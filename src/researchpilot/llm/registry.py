"""Provider 注册表 / 工厂。

把“配置里写供应商名字”与“实例化具体方言实现”这两件事分开：
新增供应商只需要实现 ``LLMProvider`` 并在这里注册，
配置层与调用层都不需要改动。
"""

from __future__ import annotations

from typing import TypeVar

import httpx

from researchpilot.config import ResolvedLLMConfig
from researchpilot.errors import UnknownProviderError
from researchpilot.llm.echo import EchoProvider
from researchpilot.llm.openai_compatible import OpenAICompatibleProvider
from researchpilot.llm.provider import LLMProvider

ProviderT = TypeVar("ProviderT", bound=LLMProvider)

#: dialect -> 实现类
DIALECTS: dict[str, type[LLMProvider]] = {
    EchoProvider.dialect: EchoProvider,
    OpenAICompatibleProvider.dialect: OpenAICompatibleProvider,
}


def register_dialect(dialect: str, provider_cls: type[ProviderT]) -> type[ProviderT]:
    """注册新的方言实现（也可用于测试注入替身）。"""
    DIALECTS[dialect] = provider_cls
    return provider_cls


def build_provider(
    config: ResolvedLLMConfig,
    *,
    client: httpx.AsyncClient | None = None,
    retry_base_delay_s: float | None = None,
) -> LLMProvider:
    """按 ``config.dialect`` 实例化 Provider。

    传入 ``client`` 时由调用方负责关闭；不传则由 Provider 自建并自管。
    """
    try:
        provider_cls = DIALECTS[config.dialect]
    except KeyError:
        known = ", ".join(sorted(DIALECTS))
        raise UnknownProviderError(
            f"供应商 {config.provider!r} 使用的方言 {config.dialect!r} 尚未实现。"
            f"已实现方言：{known}。"
        ) from None
    return provider_cls(config, client=client, retry_base_delay_s=retry_base_delay_s)
