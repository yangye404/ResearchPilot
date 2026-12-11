"""OpenAI 兼容方言的传输、解析与错误归类测试。

全部使用 ``httpx.MockTransport`` 替换网络层：既覆盖了真实的请求构造与响应解析
代码路径，又完全不需要 API Key 与外网。
"""

from __future__ import annotations

import json

import httpx
import pytest

from researchpilot.config import ResolvedLLMConfig
from researchpilot.errors import (
    CapabilityNotSupportedError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from researchpilot.llm import ChatMessage, ToolSpec, build_provider
from researchpilot.llm.types import ToolCall


def _json_response(payload: dict, status: int = 200) -> httpx.Response:
    return httpx.Response(status, json=payload)


def _chat_payload(**message_overrides) -> dict:
    message = {"role": "assistant", "content": "hello"}
    message.update(message_overrides)
    return {
        "id": "chatcmpl-test",
        "model": "test-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }


class TestRequestConstruction:
    async def test_chat_posts_to_chat_completions_with_bearer_auth(
        self, openai_config, mock_client_factory
    ):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _json_response(_chat_payload())

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client) as provider:
            await provider.chat([ChatMessage.user("hi")])

        assert len(captured) == 1
        request = captured[0]
        assert request.method == "POST"
        assert str(request.url) == "https://llm.test/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer sk-test-not-a-real-key"

        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["messages"] == [{"role": "user", "content": "hi"}]
        assert body["stream"] is False
        assert "tools" not in body

    async def test_tools_are_serialized_in_openai_shape(self, openai_config, mock_client_factory):
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _json_response(_chat_payload())

        tool = ToolSpec(
            name="search",
            description="search papers",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}},
        )
        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client) as provider:
            await provider.chat([ChatMessage.user("hi")], tools=[tool], tool_choice="auto")

        body = json.loads(captured[0].content)
        assert body["tool_choice"] == "auto"
        assert body["tools"] == [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "search papers",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                },
            }
        ]

    async def test_assistant_tool_history_round_trips(self, openai_config, mock_client_factory):
        """多轮工具调用历史必须按协议原样回传，否则后续阶段无法续写对话。"""
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _json_response(_chat_payload())

        call = ToolCall(id="call_1", name="search", arguments='{"q": "agents"}')
        messages = [
            ChatMessage.user("find papers"),
            ChatMessage.assistant("", tool_calls=[call]),
            ChatMessage.tool('{"hits": 2}', tool_call_id="call_1", name="search"),
        ]
        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client) as provider:
            await provider.chat(messages)

        body = json.loads(captured[0].content)
        assert body["messages"][1]["tool_calls"][0]["function"]["name"] == "search"
        assert body["messages"][2]["tool_call_id"] == "call_1"
        assert body["messages"][2]["role"] == "tool"

    async def test_trailing_slash_in_base_url_is_normalized(self, mock_client_factory):
        config = ResolvedLLMConfig(
            provider="ollama",
            dialect="openai_compatible",
            model="qwen2.5:7b",
            base_url="http://localhost:11434/v1/",
        )
        captured: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return _json_response(_chat_payload())

        client = mock_client_factory(handler)
        async with build_provider(config, client=client) as provider:
            await provider.chat([ChatMessage.user("hi")])

        assert str(captured[0].url) == "http://localhost:11434/v1/chat/completions"
        assert "authorization" not in captured[0].headers


class TestResponseParsing:
    async def test_text_response_is_normalized(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _json_response(_chat_payload()))
        async with build_provider(openai_config, client=client) as provider:
            result = await provider.chat([ChatMessage.user("hi")])

        assert result.content == "hello"
        assert result.finish_reason == "stop"
        assert result.model == "test-model"
        assert result.usage.total_tokens == 8
        assert result.has_tool_calls is False

    async def test_tool_call_response_is_normalized(self, openai_config, mock_client_factory):
        payload = _chat_payload(
            content=None,
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city": "Shanghai"}',
                    },
                }
            ],
        )
        payload["choices"][0]["finish_reason"] = "tool_calls"
        client = mock_client_factory(lambda _: _json_response(payload))

        async with build_provider(openai_config, client=client) as provider:
            result = await provider.chat([ChatMessage.user("weather?")])

        assert result.content == ""
        assert result.finish_reason == "tool_calls"
        assert result.tool_calls[0].name == "get_weather"
        assert result.tool_calls[0].parsed_arguments() == {"city": "Shanghai"}

    async def test_dict_arguments_are_normalized_to_json_string(self):
        call = ToolCall.from_openai(
            {
                "id": "call_1",
                "function": {"name": "search", "arguments": {"q": "agents"}},
            }
        )
        assert json.loads(call.arguments) == {"q": "agents"}

    async def test_malformed_arguments_do_not_crash(self):
        call = ToolCall.from_openai(
            {"id": "c", "function": {"name": "s", "arguments": "{not json"}}
        )
        assert call.arguments == "{not json"
        assert call.parsed_arguments() == {}

    async def test_missing_choices_raises_response_error(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _json_response({"model": "m"}))
        async with build_provider(openai_config, client=client) as provider:
            with pytest.raises(ProviderResponseError):
                await provider.chat([ChatMessage.user("hi")])

    async def test_non_json_body_raises_response_error(self, openai_config, mock_client_factory):
        client = mock_client_factory(
            lambda _: httpx.Response(200, text="<html>gateway error</html>")
        )
        async with build_provider(openai_config, client=client) as provider:
            with pytest.raises(ProviderResponseError) as excinfo:
                await provider.chat([ChatMessage.user("hi")])
        assert "gateway error" in str(excinfo.value)

    async def test_fetch_models_lists_ids(self, openai_config, mock_client_factory):
        client = mock_client_factory(
            lambda _: _json_response({"data": [{"id": "test-model"}, {"id": "other"}]})
        )
        async with build_provider(openai_config, client=client) as provider:
            assert await provider.fetch_models() == ["test-model", "other"]


class TestErrorClassification:
    async def test_401_raises_auth_error_without_retrying(self, openai_config, mock_client_factory):
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response({"error": {"message": "invalid api key"}}, status=401)

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(ProviderAuthError):
                await provider.chat([ChatMessage.user("hi")])

        assert calls["n"] == 1

    async def test_429_is_retried_then_succeeds(self, openai_config, mock_client_factory):
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return _json_response({"error": {"message": "rate limited"}}, status=429)
            return _json_response(_chat_payload())

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            result = await provider.chat([ChatMessage.user("hi")])

        assert calls["n"] == 2
        assert result.content == "hello"

    async def test_429_exhausting_retries_raises_rate_limit_error(
        self, openai_config, mock_client_factory
    ):
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return _json_response({"error": {"message": "slow down"}}, status=429)

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(ProviderRateLimitError):
                await provider.chat([ChatMessage.user("hi")])

        assert calls["n"] == openai_config.max_retries + 1

    async def test_5xx_is_retried(self, openai_config, mock_client_factory):
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] < 3:
                return _json_response({"error": "boom"}, status=503)
            return _json_response(_chat_payload())

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            result = await provider.chat([ChatMessage.user("hi")])

        assert calls["n"] == 3
        assert result.content == "hello"

    async def test_timeout_raises_timeout_error_after_retries(
        self, openai_config, mock_client_factory
    ):
        calls = {"n": 0}

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            raise httpx.ConnectTimeout("timed out", request=request)

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(ProviderTimeoutError):
                await provider.chat([ChatMessage.user("hi")])

        assert calls["n"] == openai_config.max_retries + 1

    async def test_400_rejecting_tools_maps_to_capability_error(
        self, openai_config, mock_client_factory
    ):
        def handler(_: httpx.Request) -> httpx.Response:
            return _json_response(
                {"error": {"message": "This model does not support the tools parameter"}},
                status=400,
            )

        client = mock_client_factory(handler)
        tool = ToolSpec(name="search")
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(CapabilityNotSupportedError):
                await provider.chat([ChatMessage.user("hi")], tools=[tool])

    async def test_plain_400_is_a_response_error_not_a_capability_error(
        self, openai_config, mock_client_factory
    ):
        def handler(_: httpx.Request) -> httpx.Response:
            return _json_response({"error": {"message": "max_tokens too large"}}, status=400)

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(ProviderResponseError):
                await provider.chat([ChatMessage.user("hi")])

    async def test_error_messages_never_leak_the_api_key(self, openai_config, mock_client_factory):
        def handler(_: httpx.Request) -> httpx.Response:
            return _json_response({"error": {"message": "nope"}}, status=418)

        client = mock_client_factory(handler)
        async with build_provider(openai_config, client=client, retry_base_delay_s=0) as provider:
            with pytest.raises(ProviderError) as excinfo:
                await provider.chat([ChatMessage.user("hi")])
        assert openai_config.api_key not in str(excinfo.value)


class TestClientOwnership:
    async def test_injected_client_is_not_closed_by_provider(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _json_response(_chat_payload()))
        provider = build_provider(openai_config, client=client)
        await provider.aclose()
        assert client.is_closed is False
        await client.aclose()

    async def test_self_created_client_is_closed(self, openai_config):
        provider = build_provider(openai_config)
        await provider.aclose()
        assert provider._client.is_closed is True
