"""Provider 工厂与离线替身的测试。"""

from __future__ import annotations

import pytest

from researchpilot.config import ResolvedLLMConfig, Settings
from researchpilot.errors import UnknownProviderError
from researchpilot.llm import EchoProvider, LLMProvider, OpenAICompatibleProvider
from researchpilot.llm.registry import DIALECTS, build_provider, register_dialect
from researchpilot.llm.types import ChatMessage, ToolSpec


def test_registry_contains_expected_dialects():
    assert "echo" in DIALECTS
    assert "openai_compatible" in DIALECTS


def test_factory_returns_echo_provider_without_any_key(settings_factory):
    config = settings_factory(provider="echo").resolve()
    provider = build_provider(config)
    assert isinstance(provider, EchoProvider)
    assert provider.is_offline is True


def test_factory_returns_openai_compatible_provider(openai_config):
    provider = build_provider(openai_config)
    assert isinstance(provider, OpenAICompatibleProvider)
    assert provider.is_offline is False


def test_factory_rejects_unimplemented_dialect():
    config = ResolvedLLMConfig(
        provider="custom", dialect="not-implemented", model="m", base_url="https://x/v1"
    )
    with pytest.raises(UnknownProviderError) as excinfo:
        build_provider(config)
    assert "not-implemented" in str(excinfo.value)


def test_every_preset_maps_to_an_implemented_dialect():
    """预设表与方言注册表必须保持一致，否则配置能解析但实例化会崩。"""
    from researchpilot.config import PRESETS

    missing = {p.dialect for p in PRESETS.values()} - set(DIALECTS)
    assert missing == set()


def test_register_dialect_allows_extension():
    class StubProvider(EchoProvider):
        dialect = "stub-dialect"

    try:
        register_dialect("stub-dialect", StubProvider)
        config = ResolvedLLMConfig(
            provider="echo",
            dialect="stub-dialect",
            model="stub",
            base_url=None,
            api_key=None,
        )
        assert isinstance(build_provider(config), StubProvider)
    finally:
        DIALECTS.pop("stub-dialect", None)


def test_settings_to_provider_wiring_without_credentials(settings_factory):
    """配置 → Provider 的完整装配链路可以在无密钥环境下走通。"""
    settings: Settings = settings_factory(provider="echo")
    provider: LLMProvider = build_provider(settings.resolve())
    assert provider.config.model == "echo-1"


async def test_echo_provider_is_deterministic():
    config = ResolvedLLMConfig(
        provider="echo", dialect="echo", model="echo-1", base_url=None, api_key=None
    )
    async with EchoProvider(config) as provider:
        result = await provider.chat([ChatMessage.user("hello")])
        assert result.content == "echo: hello"
        assert result.finish_reason == "stop"
        assert result.tool_calls == []


async def test_echo_provider_can_emit_tool_calls_for_pipeline_tests():
    config = ResolvedLLMConfig(
        provider="echo", dialect="echo", model="echo-1", base_url=None, api_key=None
    )
    tool = ToolSpec(name="search", description="search literature")
    async with EchoProvider(config) as provider:
        result = await provider.chat([ChatMessage.user("use the tool")], tools=[tool])
        assert result.tool_calls[0].name == "search"
        assert result.finish_reason == "tool_calls"


async def test_echo_provider_health_is_offline():
    from researchpilot.llm.service import ModelService

    config = ResolvedLLMConfig(
        provider="echo", dialect="echo", model="echo-1", base_url=None, api_key=None
    )
    async with ModelService(config) as service:
        report = await service.health_check()
        assert report.ok is True
        assert report.synthetic is True
        assert "网络调用" in report.detail
