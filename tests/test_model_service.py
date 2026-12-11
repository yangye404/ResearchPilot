"""ModelService 的健康检查与工具调用能力探测测试（全部离线）。"""

from __future__ import annotations

import httpx

from researchpilot.config import ResolvedLLMConfig
from researchpilot.llm import ChatMessage, ModelService, ToolSpec


def _models_response(model: str = "test-model") -> httpx.Response:
    return httpx.Response(200, json={"data": [{"id": model}]})


def _tool_call_response() -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Shanghai"}',
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        },
    )


def _text_response(text: str = "It is sunny in Shanghai.") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
        },
    )


class TestHealthCheck:
    async def test_ok_when_models_endpoint_lists_target_model(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _models_response("test-model"))
        async with ModelService(openai_config, client=client) as service:
            report = await service.health_check()

        assert report.ok is True
        assert report.model_available is True
        assert report.synthetic is False
        assert report.latency_ms is not None
        assert "test-model" in report.detail

    async def test_ok_but_flags_missing_target_model(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _models_response("some-other-model"))
        async with ModelService(openai_config, client=client) as service:
            report = await service.health_check()

        assert report.ok is True
        assert report.model_available is False
        assert "未包含目标模型" in report.detail

    async def test_auth_failure_is_reported_as_failure(self, openai_config, mock_client_factory):
        client = mock_client_factory(
            lambda _: httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        async with ModelService(openai_config, client=client) as service:
            report = await service.health_check()

        assert report.ok is False
        assert report.error is not None
        assert "401" in report.error

    async def test_missing_models_endpoint_falls_back_to_minimal_chat(
        self, openai_config, mock_client_factory
    ):
        seen: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            if request.url.path.endswith("/models"):
                return httpx.Response(404, json={"error": "not found"})
            return _text_response("pong")

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            report = await service.health_check()

        assert report.ok is True
        assert seen == ["/v1/models", "/v1/chat/completions"]
        assert "最小对话" in report.detail

    async def test_auth_failure_does_not_fall_back(self, openai_config, mock_client_factory):
        """401 时不应再发第二次请求去掩盖配置问题。"""
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, json={"error": "unauthorized"})

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            report = await service.health_check()

        assert report.ok is False
        assert calls["n"] == 1

    async def test_transport_failure_is_reported_not_raised(
        self, openai_config, mock_client_factory
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused", request=request)

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            report = await service.health_check()

        assert report.ok is False
        assert report.error is not None
        assert report.to_dict()["latency_ms"] is not None


class TestToolCallingProbe:
    async def test_supported_when_model_returns_matching_tool_call(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _tool_call_response())
        async with ModelService(openai_config, client=client) as service:
            probe = await service.probe_tool_calling()

        assert probe.status == "supported"
        assert probe.supported is True
        assert probe.finish_reason == "tool_calls"
        assert probe.raw_tool_calls[0]["function"]["name"] == "get_weather"
        assert "tool_call" in probe.evidence

    async def test_probe_sends_a_real_tool_definition(self, openai_config, mock_client_factory):
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured.append(json.loads(request.content))
            return _tool_call_response()

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            await service.probe_tool_calling()

        assert captured[0]["tool_choice"] == "auto"
        assert captured[0]["tools"][0]["function"]["name"] == "get_weather"
        assert captured[0]["tools"][0]["function"]["parameters"]["required"] == ["city"]

    async def test_unsupported_when_model_answers_with_plain_text(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _text_response("It is 22C in Shanghai."))
        async with ModelService(openai_config, client=client) as service:
            probe = await service.probe_tool_calling()

        assert probe.status == "unsupported"
        assert probe.supported is False
        assert "未返回任何 tool_calls" in probe.evidence
        assert "22C" in probe.evidence

    async def test_unsupported_when_provider_rejects_tools_parameter(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(
            lambda _: httpx.Response(
                400,
                json={"error": {"message": "tools parameter is not supported"}},
            )
        )
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            probe = await service.probe_tool_calling()

        assert probe.status == "unsupported"
        assert probe.supported is False
        assert "拒绝 tools" in probe.evidence

    async def test_inconclusive_on_transport_failure(self, openai_config, mock_client_factory):
        """网络/鉴权问题不能判定为“不支持能力”。"""

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route to host", request=request)

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            probe = await service.probe_tool_calling()

        assert probe.status == "inconclusive"
        assert probe.supported is None
        assert probe.to_dict()["supported"] is None

    async def test_other_tool_names_still_count_as_supported(
        self, openai_config, mock_client_factory
    ):
        response = httpx.Response(
            200,
            json={
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "other_tool", "arguments": "{}"},
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
            },
        )
        client = mock_client_factory(lambda _: response)
        async with ModelService(openai_config, client=client) as service:
            probe = await service.probe_tool_calling()

        assert probe.status == "supported"
        assert "other_tool" in probe.evidence

    async def test_probe_can_use_a_custom_tool(self, openai_config, mock_client_factory):
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured.append(json.loads(request.content))
            return _text_response("no tool")

        custom = ToolSpec(name="search_papers", description="search")
        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            await service.probe_tool_calling(tool=custom)

        assert captured[0]["tools"][0]["function"]["name"] == "search_papers"


class TestServiceWiring:
    async def test_from_settings_resolves_config(self, settings_factory, monkeypatch):
        monkeypatch.setenv("RESEARCHPILOT_PROVIDER", "echo")
        service = ModelService.from_settings(settings_factory())
        try:
            assert service.config.provider == "echo"
            assert service.capabilities.supports_tools is True
            assert "synthetic" in service.capabilities.source
        finally:
            await service.aclose()

    async def test_complete_builds_message_list(self, openai_config, mock_client_factory):
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            import json

            captured.append(json.loads(request.content))
            return _text_response("done")

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            result = await service.complete("hi", system="be terse")

        assert result.content == "done"
        assert captured[0]["messages"] == [
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"},
        ]

    async def test_injected_provider_is_not_closed(self, openai_config, mock_client_factory):
        from researchpilot.llm import build_provider

        client = mock_client_factory(lambda _: _models_response())
        provider = build_provider(openai_config, client=client)
        service = ModelService(openai_config, provider=provider)
        await service.aclose()
        assert client.is_closed is False
        await client.aclose()

    async def test_chat_propagates_tool_arguments(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _tool_call_response())
        async with ModelService(openai_config, client=client) as service:
            result = await service.chat(
                [ChatMessage.user("weather?")], tools=[ToolSpec(name="get_weather")]
            )
        assert result.tool_calls[0].parsed_arguments() == {"city": "Shanghai"}

    async def test_offline_echo_service_reports_synthetic_health(self):
        config = ResolvedLLMConfig(
            provider="echo", dialect="echo", model="echo-1", base_url=None, api_key=None
        )
        async with ModelService(config) as service:
            report = await service.health_check()
        assert report.ok is True
        assert report.synthetic is True
