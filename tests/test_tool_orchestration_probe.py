"""阶段二前置探针的离线测试（MockTransport，不触网）。"""

from __future__ import annotations

import json

import httpx

from researchpilot.llm.service import ModelService
from researchpilot.llm.types import ToolCall
from researchpilot.probes.tool_orchestration import (
    TARGET_FORCED_TOOL,
    build_report,
    classify_error,
    execute_tool_call,
    probe_forced_tool_choice,
    probe_multi_turn,
    probe_parallel_calls,
    scrub,
    write_report,
)


def _tool_call(call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _response(
    tool_calls: list[dict] | None = None,
    content: str | None = None,
    finish_reason: str | None = None,
) -> httpx.Response:
    message: dict = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    if finish_reason is None:
        finish_reason = "tool_calls" if tool_calls else "stop"
    return httpx.Response(
        200,
        json={
            "model": "test-model",
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        },
    )


WEATHER = _tool_call("call_w", "get_weather", '{"city": "Shanghai"}')
CLOCK = _tool_call("call_t", "get_time", '{"city": "Shanghai"}')


class TestParallelProbe:
    async def test_passes_when_two_distinct_valid_calls_returned(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _response([WEATHER, CLOCK]))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_parallel_calls(service, attempts=1)

        assert result["status"] == "passed"
        assert result["tool_call_count"] == 2
        assert result["distinct_function_names"] == ["get_time", "get_weather"]
        assert result["finish_reason"] == "tool_calls"

    async def test_single_call_is_inconclusive_not_failed(self, openai_config, mock_client_factory):
        """只返回一个调用时，只能说本次未观察到并行，不能断言不支持。"""
        client = mock_client_factory(lambda _: _response([WEATHER]))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_parallel_calls(service, attempts=1)

        assert result["status"] == "inconclusive"
        assert result["tool_call_count"] == 1
        assert "不能据此判定不支持" in result["note"]

    async def test_same_function_twice_does_not_count_as_parallel(
        self, openai_config, mock_client_factory
    ):
        duplicate = _tool_call("call_w2", "get_weather", '{"city": "Beijing"}')
        client = mock_client_factory(lambda _: _response([WEATHER, duplicate]))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_parallel_calls(service, attempts=1)

        assert result["status"] == "inconclusive"
        assert result["distinct_function_names"] == ["get_weather"]

    async def test_invalid_arguments_do_not_count(self, openai_config, mock_client_factory):
        broken = _tool_call("call_b", "get_time", "{not json")
        client = mock_client_factory(lambda _: _response([WEATHER, broken]))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_parallel_calls(service, attempts=1)

        assert result["status"] == "inconclusive"
        assert result["tool_call_count"] == 2
        assert result["distinct_function_names"] == ["get_weather"]

    async def test_auth_error_is_failed_and_not_retried(self, openai_config, mock_client_factory):
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            return httpx.Response(401, json={"error": {"message": "bad key"}})

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            result = await probe_parallel_calls(service, attempts=3)

        assert result["status"] == "failed"
        assert result["error_category"] == "auth"
        assert calls["n"] == 1

    async def test_provider_retry_absorbs_transient_failure(
        self, openai_config, mock_client_factory
    ):
        """503 由 Provider 内建退避重试吸收，因此探针层面仍记作第 1 次尝试。"""
        calls = {"n": 0}

        def handler(_: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(503, json={"error": "busy"})
            return _response([WEATHER, CLOCK])

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            result = await probe_parallel_calls(service, attempts=2)

        assert result["status"] == "passed"
        assert calls["n"] == 2
        assert result["attempts_used"] == 1


class TestForcedToolChoice:
    async def test_uses_function_object_format_and_passes(self, openai_config, mock_client_factory):
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content))
            return _response([CLOCK])

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            result = await probe_forced_tool_choice(service)

        assert result["status"] == "passed"
        assert result["format_used"] == "function_object"
        assert captured[0]["tool_choice"] == {
            "type": "function",
            "function": {"name": TARGET_FORCED_TOOL},
        }

    async def test_falls_back_to_legacy_format_on_400(self, openai_config, mock_client_factory):
        captured: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            captured.append(body)
            if "type" in body["tool_choice"]:
                return httpx.Response(
                    400, json={"error": {"message": "invalid tool_choice format"}}
                )
            return _response([CLOCK])

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            result = await probe_forced_tool_choice(service)

        assert result["status"] == "passed"
        assert result["format_used"] == "legacy_function_object"
        assert len(captured) == 2
        assert "type" not in captured[1]["tool_choice"]

    async def test_reports_api_param_incompatibility_when_all_formats_rejected(
        self, openai_config, mock_client_factory
    ):
        def handler(_: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": {"message": "tool_choice is not valid here"}})

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client, retry_base_delay_s=0) as service:
            result = await probe_forced_tool_choice(service)

        assert result["status"] == "failed"
        assert result["error_category"] == "api_param_incompatible"
        assert len(result["formats_tried"]) == 2

    async def test_wrong_function_is_reported_as_ignored(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _response([WEATHER]))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_forced_tool_choice(service)

        assert result["status"] == "failed"
        assert result["error_category"] == "tool_choice_ignored"

    async def test_no_tool_calls_at_all_is_reported(self, openai_config, mock_client_factory):
        client = mock_client_factory(lambda _: _response(content="It is 9am."))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_forced_tool_choice(service)

        assert result["status"] == "failed"
        assert result["error_category"] == "tool_choice_ignored"


class TestMultiTurnProbe:
    async def test_round_trip_preserves_ids_and_sends_tool_role(
        self, openai_config, mock_client_factory
    ):
        round2_bodies: list[dict] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "tools" in body:
                return _response([WEATHER, CLOCK])
            round2_bodies.append(body)
            return _response(content="It is 22 degrees and clear in Shanghai; local time is 09:00.")

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            result = await probe_multi_turn(service)

        assert result["status"] == "passed"
        assert result["tool_call_ids_match"] is True
        assert len(round2_bodies) == 1

        messages = round2_bodies[0]["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool"]
        assert messages[1]["tool_calls"][0]["id"] == "call_w"
        assert messages[2]["tool_call_id"] == "call_w"
        assert messages[3]["tool_call_id"] == "call_t"
        assert json.loads(messages[2]["content"])["temperature_c"] == 22
        assert result["round2"]["references_tool_results"] is True

    async def test_unknown_function_is_recorded_and_reported(
        self, openai_config, mock_client_factory
    ):
        bogus = _tool_call("call_x", "delete_everything", '{"city": "Shanghai"}')

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "tools" in body:
                return _response([bogus])
            return _response(content="22 degrees, 09:00.")

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            result = await probe_multi_turn(service)

        assert result["executions"][0]["ok"] is False
        assert result["executions"][0]["error"] == "unknown_tool"

    async def test_no_tool_calls_in_round_one_is_inconclusive(
        self, openai_config, mock_client_factory
    ):
        client = mock_client_factory(lambda _: _response(content="I cannot call tools."))
        async with ModelService(openai_config, client=client) as service:
            result = await probe_multi_turn(service)

        assert result["status"] == "inconclusive"

    async def test_answer_without_tool_values_is_inconclusive(
        self, openai_config, mock_client_factory
    ):
        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            if "tools" in body:
                return _response([WEATHER])
            return _response(content="I have noted your request.")

        client = mock_client_factory(handler)
        async with ModelService(openai_config, client=client) as service:
            result = await probe_multi_turn(service)

        assert result["status"] == "inconclusive"
        assert result["round2"]["references_tool_results"] is False


class TestLocalExecution:
    def test_simulates_known_tool(self):
        execution = execute_tool_call(
            ToolCall(id="c1", name="get_weather", arguments='{"city": "Shanghai"}')
        )
        assert execution.ok is True
        assert execution.result == {
            "temperature_c": 22,
            "condition": "clear",
            "city": "Shanghai",
        }

    def test_rejects_unknown_tool(self):
        execution = execute_tool_call(
            ToolCall(id="c1", name="run_shell", arguments='{"cmd": "rm -rf /"}')
        )
        assert execution.ok is False
        assert execution.error == "unknown_tool"
        assert execution.result is None

    def test_rejects_invalid_json(self):
        execution = execute_tool_call(ToolCall(id="c1", name="get_weather", arguments="{oops"))
        assert execution.ok is False
        assert execution.error == "invalid_json_arguments"

    def test_rejects_missing_required_argument(self):
        execution = execute_tool_call(ToolCall(id="c1", name="get_weather", arguments="{}"))
        assert execution.ok is False
        assert execution.error == "schema_violation"

    def test_rejects_wrong_argument_type(self):
        execution = execute_tool_call(ToolCall(id="c1", name="get_time", arguments='{"city": 123}'))
        assert execution.ok is False
        assert execution.error == "schema_violation"


class TestReportSafety:
    SECRET = "sk-do-not-leak-this-1234567890"

    def test_report_never_contains_the_api_key(self, openai_config):
        from dataclasses import replace

        config = replace(openai_config, api_key=self.SECRET)
        report = build_report(
            config,
            parallel={"status": "passed", "note": "ok"},
            forced={"status": "passed", "note": "ok"},
            multi_turn={"status": "passed", "note": "ok"},
        )
        text = json.dumps(report, ensure_ascii=False)
        assert self.SECRET not in text
        assert report["api_key_configured"] is True
        assert report["summary"]["passed"] == [
            "parallel_tool_calls",
            "forced_tool_choice",
            "multi_turn_roundtrip",
        ]

    def test_scrub_removes_bearer_and_sk_tokens(self):
        raw = "Authorization: Bearer abc.def-123 and key sk-abcdef123456"
        cleaned = scrub(raw)
        assert "abc.def-123" not in cleaned
        assert "sk-abcdef123456" not in cleaned
        assert "<redacted>" in cleaned

    def test_written_report_is_valid_json(self, openai_config, tmp_path):
        report = build_report(
            openai_config,
            parallel={"status": "inconclusive", "note": "single call"},
            forced={"status": "failed", "note": "rejected"},
            multi_turn={"status": "not_run", "note": "skipped"},
        )
        path = write_report(report, tmp_path / "reports" / "probe.json")
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert loaded["summary"] == {
            "passed": [],
            "failed": ["forced_tool_choice"],
            "inconclusive": ["parallel_tool_calls"],
            "not_run": ["multi_turn_roundtrip"],
        }

    def test_error_classification_covers_categories(self):
        from researchpilot.errors import (
            ProviderAuthError,
            ProviderRateLimitError,
            ProviderResponseError,
            ProviderTimeoutError,
        )

        assert classify_error(ProviderAuthError("401")) == "auth"
        assert classify_error(ProviderRateLimitError("429")) == "rate_limit"
        assert classify_error(ProviderTimeoutError("timeout")) == "network_timeout"
        assert (
            classify_error(ProviderResponseError("HTTP 400 bad", status_code=400))
            == "api_param_incompatible"
        )
        assert (
            classify_error(ProviderResponseError("HTTP 404 nope", status_code=404))
            == "model_or_endpoint_not_found"
        )
        assert classify_error(ValueError("boom")) == "local_probe_bug"
