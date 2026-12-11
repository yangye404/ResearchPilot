"""可选的在线测试：真实调用供应商 API。

设计动机：真实网络调用的失败模式（鉴权、限流、能力差异）无法被 mock 覆盖，
所以需要这类测试；但它们**绝不能**成为默认测试的一部分，否则 CI 与本地开发会被
密钥和网络拖垮。

启用方式（两个条件都满足才会执行）：

    RESEARCHPILOT_ENABLE_LIVE_TESTS=1
    存在对应供应商的 API Key（例如 DEEPSEEK_API_KEY）

    pytest -m live
"""

from __future__ import annotations

import os

import pytest

from researchpilot.config import PRESETS, Settings, load_settings
from researchpilot.errors import ConfigError
from researchpilot.llm.service import ModelService
from researchpilot.llm.types import ChatMessage

pytestmark = pytest.mark.live

LIVE_PROVIDERS = ("deepseek", "openai", "dashscope", "moonshot", "zhipu")


def _live_enabled() -> bool:
    return (os.environ.get("RESEARCHPILOT_ENABLE_LIVE_TESTS") or "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _configured_provider() -> str | None:
    """返回一个当前环境里真正具备密钥的供应商。"""
    explicit = (os.environ.get("RESEARCHPILOT_PROVIDER") or "").strip().lower()
    if explicit and explicit in PRESETS:
        preset = PRESETS[explicit]
        if not preset.requires_api_key:
            return explicit
        if os.environ.get("RESEARCHPILOT_API_KEY"):
            return explicit
        if any(os.environ.get(name) for name in preset.api_key_envs):
            return explicit
    for name in LIVE_PROVIDERS:
        preset = PRESETS[name]
        if any(os.environ.get(env_name) for env_name in preset.api_key_envs):
            return name
    return None


requires_live_credentials = pytest.mark.skipif(
    not _live_enabled() or _configured_provider() is None,
    reason=("在线测试未启用：需要 RESEARCHPILOT_ENABLE_LIVE_TESTS=1 且配置了真实 API Key"),
)


@requires_live_credentials
async def test_live_health_check_succeeds():
    """真实端点应当可达、鉴权通过且目标模型可见。"""
    settings = Settings(provider=_configured_provider(), _env_file=None)
    async with ModelService.from_settings(settings) as service:
        report = await service.health_check()

    assert report.ok is True, f"健康检查失败：{report.error or report.detail}"
    assert report.synthetic is False


@requires_live_credentials
async def test_live_completion_returns_text():
    """真实补全调用应当返回可解析的结果。"""
    settings = Settings(provider=_configured_provider(), _env_file=None)
    async with ModelService.from_settings(settings) as service:
        result = await service.chat(
            [ChatMessage.user("Reply with the single word: pong")],
            temperature=0.0,
            max_tokens=16,
        )

    assert result.content.strip() != ""


@requires_live_credentials
async def test_live_tool_calling_probe_reports_evidence():
    """在线探测必须给出结论与证据，并把结论写入报告供人工核对。"""
    settings = Settings(provider=_configured_provider(), _env_file=None)
    async with ModelService.from_settings(settings) as service:
        probe = await service.probe_tool_calling()

    print(f"\n[live] tool-calling evidence: {probe.to_dict()}")
    if probe.status == "inconclusive":
        pytest.skip(f"网络或鉴权问题导致无法判定：{probe.evidence}")
    assert probe.supported is not None


def test_live_tests_are_skipped_without_credentials():
    """这条测试本身永远可运行：确认缺少密钥时配置会明确报错而不是静默通过。"""
    if _configured_provider() is not None:
        pytest.skip("当前环境存在真实密钥，跳过“无密钥”分支")
    with pytest.raises(ConfigError):
        load_settings(env_file=None, provider="deepseek").resolve()
