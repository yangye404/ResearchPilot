"""测试隔离设施。

核心目标：**任何单元测试都不需要真实 API Key，也不会碰到真实网络**。

三层隔离：

1. 环境隔离：清掉进程里所有 ``RESEARCHPILOT_*`` 与 ``*_API_KEY`` 变量，
   避免开发者本机的密钥意外影响断言（也让“删掉密钥仍能跑通”成为可验证的事实）；
2. 文件隔离：把工作目录切到临时目录，防止读到仓库根目录的真实 ``.env``；
3. 传输隔离：用 ``httpx.MockTransport`` 替换 HTTP 传输层，
   于是“真实 API 调用路径”能在离线状态下被完整测试。
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator

import httpx
import pytest

from researchpilot.config import ResolvedLLMConfig, Settings


@pytest.fixture(autouse=True)
def isolated_environment(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> Iterator[None]:
    # `live` 用例是显式 opt-in 的真实调用，必须能读到开发者提供的凭证，
    # 因此不参与“清空密钥”的隔离；离线用例仍然完全隔离。
    if request.node.get_closest_marker("live") is None:
        for name in list(os.environ):
            if name.startswith("RESEARCHPILOT_") or name.endswith("_API_KEY"):
                monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    yield


@pytest.fixture
def settings_factory() -> Callable[..., Settings]:
    """构造 Settings，默认不读任何 .env 文件。"""

    def _make(env_file=None, **overrides) -> Settings:
        base = {"_env_file": env_file}
        base.update(overrides)
        return Settings(**base)

    return _make


@pytest.fixture
def openai_config() -> ResolvedLLMConfig:
    """指向假端的运行时配置；api_key 为明显的假值。"""
    return ResolvedLLMConfig(
        provider="openai",
        dialect="openai_compatible",
        model="test-model",
        base_url="https://llm.test/v1",
        api_key="sk-test-not-a-real-key",
        timeout_s=5.0,
        connect_timeout_s=2.0,
        max_retries=2,
        documented_supports_tools=True,
    )


Handler = Callable[[httpx.Request], httpx.Response]


@pytest.fixture
def mock_client_factory() -> Callable[[Handler], httpx.AsyncClient]:
    """把处理器包装成可注入的 httpx.AsyncClient。"""
    created: list[httpx.AsyncClient] = []

    def _make(handler: Handler) -> httpx.AsyncClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        created.append(client)
        return client

    return _make
