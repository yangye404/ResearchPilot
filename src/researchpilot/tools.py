"""受控的本地工具注册表与工具调用循环。

安全边界：

* 只有注册表里的函数可以被调用，模型给出的函数名不会被当成可执行符号；
* 参数必须是 JSON 对象，并按工具声明的 schema 校验；
* 工具错误以结构化结果返回（``content = {"error": ...}``），不会抛出到模型侧；
* 所有工具都是只读、无副作用的，第一版不提供 shell / 文件 / 网络工具。

这套工具层与阶段一探针里的一次性模拟执行**刻意分开**：探针只服务于诊断，
这里是可以被真实 Agent 复用的注册表。
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from researchpilot.llm.types import ChatMessage, ChatResult, ToolCall, ToolSpec
from researchpilot.repositories import PaperRepository

ToolHandler = Callable[[dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """一个可被模型调用的本地工具。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler

    def to_spec(self) -> ToolSpec:
        return ToolSpec(name=self.name, description=self.description, parameters=self.parameters)


@dataclass(slots=True)
class ToolResult:
    """一次工具执行结果，始终携带原始 ``tool_call_id``。"""

    tool_call_id: str
    name: str
    ok: bool
    content: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_message(self) -> ChatMessage:
        return ChatMessage.tool(
            json.dumps(self.content, ensure_ascii=False), tool_call_id=self.tool_call_id
        )


@dataclass(slots=True)
class ToolChatResult:
    """一轮受控工具对话的最终结果。"""

    final: ChatResult
    messages: list[ChatMessage]
    tool_results: list[ToolResult]
    rounds: int
    stop_reason: str


def _parse_arguments(raw: str) -> tuple[dict[str, Any] | None, bool]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return None, False
    if not isinstance(parsed, dict):
        return None, False
    return parsed, True


def _matches_schema(parameters: dict[str, Any], arguments: dict[str, Any]) -> bool:
    for required in parameters.get("required", []):
        if required not in arguments:
            return False
    properties = parameters.get("properties", {})
    type_map = {
        "string": str,
        "integer": int,
        "number": (int, float),
        "boolean": bool,
        "array": list,
        "object": dict,
    }
    for name, value in arguments.items():
        expected = (properties.get(name) or {}).get("type")
        python_type = type_map.get(expected)
        if python_type is None:
            continue
        if expected in {"integer", "number"} and isinstance(value, bool):
            return False
        if not isinstance(value, python_type):
            return False
    return True


class ToolRegistry:
    """白名单工具注册表。"""

    def __init__(self, tools: Sequence[ToolDefinition] = ()) -> None:
        self._tools: dict[str, ToolDefinition] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: ToolDefinition) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具 {tool.name!r} 已注册")
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    @property
    def specs(self) -> list[ToolSpec]:
        return [tool.to_spec() for tool in self._tools.values()]

    def execute(self, call: ToolCall) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content={"error": "unknown_tool", "tool": call.name},
                error="unknown_tool",
            )

        arguments, valid_json = _parse_arguments(call.arguments)
        if not valid_json or arguments is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content={"error": "invalid_json_arguments"},
                error="invalid_json_arguments",
            )
        if not _matches_schema(tool.parameters, arguments):
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content={"error": "schema_violation", "arguments": arguments},
                error="schema_violation",
            )

        try:
            content = tool.handler(arguments)
        except Exception as exc:  # 工具内部异常不能冒泡成工作流崩溃
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                ok=False,
                content={"error": "tool_execution_failed", "detail": str(exc)[:300]},
                error="tool_execution_failed",
            )
        return ToolResult(tool_call_id=call.id, name=call.name, ok=True, content=content)

    def execute_all(
        self, calls: Sequence[ToolCall], *, max_calls: int, used_calls: int = 0
    ) -> list[ToolResult]:
        """执行一批调用；超出预算的调用会得到结构化错误而不是静默丢弃。"""
        results: list[ToolResult] = []
        executed = used_calls
        for call in calls:
            if executed >= max_calls:
                results.append(
                    ToolResult(
                        tool_call_id=call.id,
                        name=call.name,
                        ok=False,
                        content={"error": "tool_call_budget_exceeded"},
                        error="tool_call_budget_exceeded",
                    )
                )
                continue
            results.append(self.execute(call))
            executed += 1
        return results


async def run_tool_chat(
    model: Any,
    messages: Sequence[ChatMessage],
    registry: ToolRegistry,
    *,
    max_tool_calls: int = 8,
    max_rounds: int = 3,
) -> ToolChatResult:
    """有界的工具调用循环。

    ``model`` 只需实现 ``async chat(messages, *, tools=...)``，因此
    :class:`researchpilot.llm.service.ModelService` 可以直接传入。

    终止条件：模型不再请求工具、达到工具调用预算、或达到最大轮数。
    """
    conversation = list(messages)
    tool_results: list[ToolResult] = []
    stop_reason = "max_rounds"
    final: ChatResult | None = None

    for round_index in range(1, max_rounds + 1):
        final = await model.chat(
            conversation, tools=registry.specs, tool_choice="auto", temperature=0.0
        )
        conversation.append(ChatMessage.assistant(final.content, tool_calls=final.tool_calls))
        if not final.tool_calls:
            stop_reason = "no_tool_calls"
            break

        batch = registry.execute_all(
            final.tool_calls, max_calls=max_tool_calls, used_calls=len(tool_results)
        )
        tool_results.extend(batch)
        for result in batch:
            conversation.append(result.to_message())

        if any(result.error == "tool_call_budget_exceeded" for result in batch):
            stop_reason = "tool_call_budget"
            break
        if round_index == max_rounds:
            stop_reason = "max_rounds"

    assert final is not None
    return ToolChatResult(
        final=final,
        messages=conversation,
        tool_results=tool_results,
        rounds=round_index if "round_index" in locals() else 0,
        stop_reason=stop_reason,
    )


def build_default_registry(repository: PaperRepository) -> ToolRegistry:
    """构建第一版只读工具集。"""

    def get_paper_metadata(arguments: dict[str, Any]) -> dict[str, Any]:
        paper_id = str(arguments["paper_id"])
        paper = repository.get(paper_id)
        if paper is None:
            return {"error": "paper_not_found", "paper_id": paper_id}
        return paper.model_dump(mode="json")

    def search_local_papers(arguments: dict[str, Any]) -> dict[str, Any]:
        results = repository.search(
            [str(arguments["query"])],
            year_from=int(arguments["year_from"]),
            year_to=int(arguments["year_to"]),
        )
        return {
            "data_source": "local_simulated",
            "papers": [
                {"paper_id": paper.paper_id, "title": paper.title, "year": paper.year}
                for paper in results
            ],
        }

    return ToolRegistry(
        [
            ToolDefinition(
                name="get_paper_metadata",
                description="Look up a mock paper's metadata by paper_id.",
                parameters={
                    "type": "object",
                    "properties": {"paper_id": {"type": "string"}},
                    "required": ["paper_id"],
                },
                handler=get_paper_metadata,
            ),
            ToolDefinition(
                name="search_local_papers",
                description="Search the local simulated paper dataset.",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "year_from": {"type": "integer"},
                        "year_to": {"type": "integer"},
                    },
                    "required": ["query", "year_from", "year_to"],
                },
                handler=search_local_papers,
            ),
        ]
    )
