"""C25-C35：工具调用循环、路由校验与预算。"""

from __future__ import annotations

import json

import pytest

from research_helpers import ScriptedChatModel, text_result, tool_result
from researchpilot.agents.model import (
    AgentRole,
    BudgetExceededError,
    ModelGateway,
    ModelOutputError,
    ModelRequest,
    ServiceResearchModel,
    extract_json_object,
)
from researchpilot.agents.offline import OfflineResearchModel
from researchpilot.errors import ProviderResponseError
from researchpilot.llm.types import ChatMessage, ChatResult, ToolCall
from researchpilot.repositories import MockPaperRepository
from researchpilot.tools import (
    ToolDefinition,
    ToolRegistry,
    build_default_registry,
    run_tool_chat,
)


def _call(
    call_id: str, name: str, arguments: str = '{"paper_id": "mock-smoke-2024-01"}'
) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=arguments)


async def test_final_answer_without_tool_calls():
    model = ScriptedChatModel([text_result("直接回答")])
    result = await run_tool_chat(
        model, [ChatMessage.user("hi")], build_default_registry(MockPaperRepository())
    )
    assert result.final.content == "直接回答"
    assert result.rounds == 1
    assert result.stop_reason == "no_tool_calls"
    assert result.tool_results == []


async def test_single_tool_call_is_executed_and_returned():
    registry = build_default_registry(MockPaperRepository())
    model = ScriptedChatModel(
        [
            tool_result([_call("c1", "get_paper_metadata")]),
            text_result("已获取元数据"),
        ]
    )
    result = await run_tool_chat(model, [ChatMessage.user("hi")], registry)

    assert result.stop_reason == "no_tool_calls"
    assert result.rounds == 2
    assert len(result.tool_results) == 1
    assert result.tool_results[0].ok is True
    assert result.tool_results[0].content["paper_id"] == "mock-smoke-2024-01"
    roles = [message.role for message in result.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]


async def test_multiple_tool_calls_are_all_executed():
    registry = build_default_registry(MockPaperRepository())
    calls = [
        _call("c1", "get_paper_metadata"),
        _call("c2", "get_paper_metadata", '{"paper_id": "mock-smoke-2025-02"}'),
    ]
    model = ScriptedChatModel([tool_result(calls), text_result("done")])
    result = await run_tool_chat(model, [ChatMessage.user("hi")], registry)

    assert len(result.tool_results) == 2
    assert [item.tool_call_id for item in result.tool_results] == ["c1", "c2"]
    assert all(item.ok for item in result.tool_results)


async def test_tool_call_ids_are_preserved_in_messages():
    registry = build_default_registry(MockPaperRepository())
    calls = [
        _call("call-a", "get_paper_metadata"),
        _call(
            "call-b",
            "search_local_papers",
            '{"query": "smoke", "year_from": 2024, "year_to": 2026}',
        ),
    ]
    model = ScriptedChatModel([tool_result(calls), text_result("done")])
    result = await run_tool_chat(model, [ChatMessage.user("hi")], registry)

    tool_messages = [message for message in result.messages if message.role == "tool"]
    assert [message.tool_call_id for message in tool_messages] == ["call-a", "call-b"]
    for message, item in zip(tool_messages, result.tool_results, strict=True):
        assert json.loads(message.content) == item.content


def test_unknown_tool_is_rejected_without_execution():
    registry = build_default_registry(MockPaperRepository())
    result = registry.execute(_call("c1", "run_shell", '{"cmd": "rm -rf /"}'))
    assert result.ok is False
    assert result.error == "unknown_tool"
    assert result.content["error"] == "unknown_tool"


def test_invalid_json_arguments_are_rejected():
    registry = build_default_registry(MockPaperRepository())
    result = registry.execute(_call("c1", "get_paper_metadata", "{not json"))
    assert result.ok is False
    assert result.error == "invalid_json_arguments"


def test_schema_violation_is_rejected():
    registry = build_default_registry(MockPaperRepository())
    result = registry.execute(_call("c1", "get_paper_metadata", "{}"))
    assert result.ok is False
    assert result.error == "schema_violation"


def test_tool_handler_failure_is_structured():
    def boom(arguments: dict) -> dict:
        raise RuntimeError("工具内部炸了")

    registry = ToolRegistry(
        [
            ToolDefinition(
                name="boom",
                description="always fails",
                parameters={"type": "object", "properties": {}, "required": []},
                handler=boom,
            )
        ]
    )
    result = registry.execute(ToolCall(id="c1", name="boom", arguments="{}"))
    assert result.ok is False
    assert result.error == "tool_execution_failed"
    assert "工具内部炸了" in result.content["detail"]


async def test_model_failure_propagates_as_provider_error():
    registry = build_default_registry(MockPaperRepository())
    model = ScriptedChatModel([ProviderResponseError("HTTP 500 boom", status_code=500)])
    with pytest.raises(ProviderResponseError):
        await run_tool_chat(model, [ChatMessage.user("hi")], registry)


def test_incomplete_model_output_fails_safely():
    with pytest.raises(ModelOutputError):
        extract_json_object("")
    with pytest.raises(ModelOutputError):
        extract_json_object('{"paper_id": "p1", "method":')
    with pytest.raises(ModelOutputError):
        extract_json_object("```json\n{broken}\n```")


def test_extract_json_handles_fenced_and_chatty_output():
    assert extract_json_object('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json_object('Sure! {"a": 2} hope that helps') == {"a": 2}


async def test_max_tool_calls_is_enforced():
    registry = build_default_registry(MockPaperRepository())
    calls = [
        _call("c1", "get_paper_metadata"),
        _call("c2", "get_paper_metadata"),
    ]
    model = ScriptedChatModel([tool_result(calls), text_result("done")])
    result = await run_tool_chat(model, [ChatMessage.user("hi")], registry, max_tool_calls=1)

    assert result.stop_reason == "tool_call_budget"
    assert len(result.tool_results) == 2
    assert result.tool_results[0].ok is True
    assert result.tool_results[1].error == "tool_call_budget_exceeded"


async def test_max_model_calls_budget_is_enforced():
    gateway = ModelGateway(OfflineResearchModel(), max_calls=1)
    request = ModelRequest(
        role=AgentRole.PLANNER,
        instruction="x",
        payload={},
        response_schema="{}",
    )
    await gateway.generate(request)
    with pytest.raises(BudgetExceededError):
        await gateway.generate(request)
    assert gateway.stats.calls == 1


async def test_service_research_model_parses_chat_result():
    class _Service:
        async def chat(self, messages, **kwargs) -> ChatResult:
            return ChatResult(content='{"ok": true}', finish_reason="stop")

    model = ServiceResearchModel(_Service())
    response = await model.generate(
        ModelRequest(
            role=AgentRole.ANALYZER,
            instruction="x",
            payload={"a": 1},
            response_schema="{}",
        )
    )
    assert response.data == {"ok": True}


async def test_service_research_model_rejects_unparsable_output():
    class _Service:
        async def chat(self, messages, **kwargs) -> ChatResult:
            return ChatResult(content="not json at all", finish_reason="stop")

    model = ServiceResearchModel(_Service())
    with pytest.raises(ModelOutputError):
        await model.generate(
            ModelRequest(
                role=AgentRole.ANALYZER,
                instruction="x",
                payload={},
                response_schema="{}",
            )
        )


async def test_service_research_model_reports_token_truncation():
    class _Service:
        async def chat(self, messages, **kwargs) -> ChatResult:
            return ChatResult(content='{"partial":', finish_reason="length")

    model = ServiceResearchModel(_Service())
    with pytest.raises(ModelOutputError, match="max_tokens"):
        await model.generate(
            ModelRequest(
                role=AgentRole.ANALYZER,
                instruction="x",
                payload={},
                response_schema="{}",
                max_tokens=4000,
            )
        )
