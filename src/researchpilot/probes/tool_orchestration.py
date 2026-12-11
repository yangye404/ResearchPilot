"""阶段二前置探测：并行工具调用、强制 tool_choice、多轮工具回传。

这是**诊断探针**，不是 Agent Loop，也不是通用 Tool Executor：

* 没有循环、规划或状态机；
* 本地"工具执行"只使用固定白名单与固定模拟结果，仅用于验证协议往返；
* 复用现有 ``ModelService`` / ``ChatMessage`` / ``ToolSpec``，不修改 Provider 行为。

运行方式::

    python -m researchpilot.probes.tool_orchestration
    python -m researchpilot.probes.tool_orchestration --out reports/custom.json

退出码：``0`` 无 ``failed``，``1`` 存在 ``failed``，``2`` 配置错误。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import platform
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from researchpilot.config import ResolvedLLMConfig, load_settings
from researchpilot.errors import (
    CapabilityNotSupportedError,
    ConfigError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
)
from researchpilot.llm.service import ModelService
from researchpilot.llm.types import ChatMessage, ChatResult, ToolCall, ToolSpec

ProbeStatus = Literal["passed", "failed", "inconclusive", "not_run"]

TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_weather",
        description="Get the current weather for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Shanghai"}},
            "required": ["city"],
        },
    ),
    ToolSpec(
        name="get_time",
        description="Get the current local time for a city.",
        parameters={
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name, e.g. Shanghai"}},
            "required": ["city"],
        },
    ),
)

TOOLS_BY_NAME: dict[str, ToolSpec] = {spec.name: spec for spec in TOOL_SPECS}

#: 固定模拟结果，不访问任何外部服务，也不使用真实用户数据。
SIMULATED_RESULTS: dict[str, dict[str, Any]] = {
    "get_weather": {"temperature_c": 22, "condition": "clear"},
    "get_time": {"iso_time": "2026-10-17T09:00:00+08:00"},
}

PARALLEL_PROMPT = (
    "I am planning my afternoon in Shanghai. I need two independent facts: "
    "(1) the current weather, and (2) the current local time. "
    "Call get_weather and get_time in the same response, one call each. "
    "Do not guess either value."
)

FORCED_PROMPT = "What is the current local time in Shanghai? Use the get_time tool."

TARGET_FORCED_TOOL = "get_time"

#: tool_choice 的两种常见线上结构，按顺序尝试。
FORCED_TOOL_CHOICE_FORMATS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("function_object", {"type": "function", "function": {"name": TARGET_FORCED_TOOL}}),
    ("legacy_function_object", {"function": {"name": TARGET_FORCED_TOOL}}),
)

_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"sk-[A-Za-z0-9]{6,}"),
)
_TOKEN_VARIANTS = ("22", "09:00", "9:00", "clear")


@dataclass(slots=True)
class ToolExecution:
    """一次本地模拟工具执行的结果。"""

    tool_call_id: str
    name: str
    arguments: dict[str, Any] | None
    arguments_valid: bool
    schema_valid: bool
    ok: bool
    result: dict[str, Any] | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_call_id": self.tool_call_id,
            "name": self.name,
            "arguments": self.arguments,
            "arguments_valid": self.arguments_valid,
            "schema_valid": self.schema_valid,
            "ok": self.ok,
            "result": self.result,
            "error": self.error,
        }


# ----------------------------------------------------------------------
# 脱敏与错误归类
# ----------------------------------------------------------------------
def scrub(text: str) -> str:
    """移除可能出现的凭证片段，保证报告可安全落盘。"""
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("<redacted>", cleaned)
    return cleaned


def _truncate(text: str, limit: int = 300) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text if len(text) <= limit else f"{text[:limit]}…"


def http_status_of(exc: BaseException) -> int | None:
    """尽力从异常中取出 HTTP 状态码，取不到则返回 None。"""
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    match = re.search(r"HTTP (\d{3})", str(exc))
    return int(match.group(1)) if match else None


def classify_error(exc: BaseException) -> str:
    """把异常归类为可区分的原因，而不是笼统的"失败"。"""
    if isinstance(exc, ProviderAuthError):
        return "auth"
    if isinstance(exc, ProviderRateLimitError):
        return "rate_limit"
    if isinstance(exc, ProviderTimeoutError):
        return "network_timeout"
    if isinstance(exc, CapabilityNotSupportedError):
        # 供应商把 tool_choice 结构问题也一并报成 400，这里按错误文本再细分一次，
        # 避免把"参数格式不兼容"误记成"模型不支持工具调用"。
        if "tool_choice" in str(exc).lower():
            return "api_param_incompatible"
        return "capability_rejected"
    if isinstance(exc, ProviderResponseError):
        status = exc.status_code
        text = str(exc).lower()
        if status == 404:
            return "model_or_endpoint_not_found"
        if any(word in text for word in ("insufficient", "balance", "quota", "余额")):
            return "quota"
        if status == 400:
            return "api_param_incompatible"
        return "http_error"
    if isinstance(exc, ProviderError):
        status = http_status_of(exc)
        if status is not None and status >= 500:
            return "upstream_5xx"
        return "network"
    return "local_probe_bug"


def _should_retry(exc: BaseException) -> bool:
    if isinstance(exc, (ProviderTimeoutError, ProviderRateLimitError)):
        return True
    if isinstance(exc, ProviderResponseError):
        return False
    if isinstance(exc, ProviderError):
        status = http_status_of(exc)
        return status is None or status >= 500
    return False


def _failure_record(attempt: int, exc: BaseException, *, stage: str) -> dict[str, Any]:
    return {
        "attempt": attempt,
        "stage": stage,
        "http_ok": False,
        "http_status": http_status_of(exc),
        "error_type": type(exc).__name__,
        "error_category": classify_error(exc),
        "error_message": scrub(_truncate(str(exc))),
    }


# ----------------------------------------------------------------------
# 本地工具执行（仅探测用，固定白名单）
# ----------------------------------------------------------------------
def parse_tool_arguments(call: ToolCall) -> tuple[dict[str, Any] | None, bool]:
    """解析工具参数；返回 (参数字典, 是否为合法 JSON 对象)。"""
    try:
        parsed = json.loads(call.arguments or "{}")
    except json.JSONDecodeError:
        return None, False
    if not isinstance(parsed, dict):
        return None, False
    return parsed, True


def validate_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> bool:
    """按工具声明的极简 schema 校验：必填项存在且字符串类型匹配。"""
    parameters = spec.parameters
    for required in parameters.get("required", []):
        if required not in arguments:
            return False
    properties = parameters.get("properties", {})
    for name, value in arguments.items():
        expected = (properties.get(name) or {}).get("type")
        if expected == "string" and not isinstance(value, str):
            return False
        if expected == "integer" and not isinstance(value, int):
            return False
        if expected == "number" and not isinstance(value, (int, float)):
            return False
    return True


def execute_tool_call(call: ToolCall) -> ToolExecution:
    """白名单校验 + 固定模拟结果；任何异常输入都安全失败。"""
    spec = TOOLS_BY_NAME.get(call.name)
    arguments, json_valid = parse_tool_arguments(call)

    if spec is None:
        return ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=arguments,
            arguments_valid=json_valid,
            schema_valid=False,
            ok=False,
            error="unknown_tool",
        )
    if not json_valid:
        return ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=None,
            arguments_valid=False,
            schema_valid=False,
            ok=False,
            error="invalid_json_arguments",
        )
    assert arguments is not None
    if not validate_arguments(spec, arguments):
        return ToolExecution(
            tool_call_id=call.id,
            name=call.name,
            arguments=arguments,
            arguments_valid=True,
            schema_valid=False,
            ok=False,
            error="schema_violation",
        )

    result = dict(SIMULATED_RESULTS[call.name])
    result["city"] = arguments.get("city")
    return ToolExecution(
        tool_call_id=call.id,
        name=call.name,
        arguments=arguments,
        arguments_valid=True,
        schema_valid=True,
        ok=True,
        result=result,
    )


# ----------------------------------------------------------------------
# 响应描述
# ----------------------------------------------------------------------
def describe_tool_call(call: ToolCall) -> dict[str, Any]:
    spec = TOOLS_BY_NAME.get(call.name)
    arguments, json_valid = parse_tool_arguments(call)
    schema_valid = bool(spec and json_valid and arguments is not None)
    if schema_valid:
        schema_valid = validate_arguments(spec, arguments or {})
    return {
        "id": call.id,
        "has_id": bool(call.id),
        "name": call.name,
        "arguments": arguments,
        "arguments_valid_json": json_valid,
        "schema_valid": schema_valid,
    }


def describe_result(result: ChatResult) -> dict[str, Any]:
    calls = [describe_tool_call(call) for call in result.tool_calls]
    valid_names = {
        call["name"] for call in calls if call["schema_valid"] and call["arguments_valid_json"]
    }
    return {
        "http_ok": True,
        "http_status": 200,
        "finish_reason": result.finish_reason,
        "tool_call_count": len(calls),
        "distinct_function_names": sorted(valid_names),
        "distinct_valid_function_count": len(valid_names),
        "tool_calls": calls,
        "content_preview": scrub(_truncate(result.content)),
    }


def _probe(status: ProbeStatus, note: str, **payload: Any) -> dict[str, Any]:
    return {"status": status, "note": note, **payload}


# ----------------------------------------------------------------------
# 探测 1：并行工具调用
# ----------------------------------------------------------------------
async def probe_parallel_calls(service: ModelService, *, attempts: int = 3) -> dict[str, Any]:
    """要求模型在同一响应中调用两个不同工具。

    只返回一个调用时记为 ``inconclusive``（模型可能选择串行），
    不据此断言模型不具备该能力。
    """
    records: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    for attempt in range(1, max(1, attempts) + 1):
        try:
            result = await service.chat(
                [ChatMessage.user(PARALLEL_PROMPT)],
                tools=list(TOOL_SPECS),
                tool_choice="auto",
                temperature=0.0,
                max_tokens=512,
            )
        except ProviderError as exc:
            records.append(_failure_record(attempt, exc, stage="request"))
            if not _should_retry(exc):
                break
            continue
        except Exception as exc:
            records.append(_failure_record(attempt, exc, stage="request"))
            break

        record = {"attempt": attempt, **describe_result(result)}
        records.append(record)
        if (
            best is None
            or record["distinct_valid_function_count"] > best["distinct_valid_function_count"]
        ):
            best = record

        valid_names = {
            call["name"]
            for call in record["tool_calls"]
            if call["schema_valid"] and call["arguments_valid_json"] and call["has_id"]
        }
        if len(valid_names) >= 2:
            return _probe(
                "passed",
                f"第 {attempt} 次尝试即返回 {len(valid_names)} 个合法且不同的工具调用。",
                attempts_used=attempt,
                attempts=records,
                finish_reason=record["finish_reason"],
                tool_call_count=record["tool_call_count"],
                distinct_function_names=sorted(valid_names),
                tool_calls=record["tool_calls"],
            )

    observed = best["tool_call_count"] if best else 0
    if best is not None:
        return _probe(
            "inconclusive",
            f"请求成功，但最多只观察到 {observed} 个工具调用；"
            "模型可能选择了串行调用，不能据此判定不支持并行。",
            attempts_used=len(records),
            attempts=records,
            finish_reason=best["finish_reason"],
            tool_call_count=observed,
            distinct_function_names=best.get("distinct_function_names", []),
            tool_calls=best["tool_calls"],
        )

    last = records[-1] if records else {}
    return _probe(
        "failed",
        "所有尝试均未获得成功响应，无法观察并行调用行为。",
        attempts_used=len(records),
        attempts=records,
        error_category=last.get("error_category"),
        http_status=last.get("http_status"),
    )


# ----------------------------------------------------------------------
# 探测 2：强制 tool_choice
# ----------------------------------------------------------------------
async def probe_forced_tool_choice(service: ModelService) -> dict[str, Any]:
    """用 ``tool_choice`` 强制指定函数，验证 API 是否接受且模型是否遵守。"""
    tried: list[dict[str, Any]] = []

    for format_name, choice in FORCED_TOOL_CHOICE_FORMATS:
        try:
            result = await service.chat(
                [ChatMessage.user(FORCED_PROMPT)],
                tools=list(TOOL_SPECS),
                tool_choice=choice,
                temperature=0.0,
                max_tokens=256,
            )
        except ProviderError as exc:
            record = _failure_record(1, exc, stage=f"tool_choice:{format_name}")
            record["format"] = format_name
            tried.append(record)
            # 400/422 说明这一种请求结构不被接受，换下一种兼容格式继续尝试。
            if http_status_of(exc) in {400, 422}:
                continue
            return _probe(
                "failed",
                f"{format_name} 格式的请求未能完成，原因：{record['error_category']}。",
                formats_tried=tried,
                error_category=record["error_category"],
                http_status=record["http_status"],
            )
        except Exception as exc:
            record = _failure_record(1, exc, stage=f"tool_choice:{format_name}")
            record["format"] = format_name
            tried.append(record)
            return _probe(
                "failed",
                "探针自身出现异常，需先修探测代码。",
                formats_tried=tried,
                error_category="local_probe_bug",
            )

        described = describe_result(result)
        tried.append({"format": format_name, **described})
        names = [call["name"] for call in described["tool_calls"]]
        target_calls = [
            call for call in described["tool_calls"] if call["name"] == TARGET_FORCED_TOOL
        ]

        if target_calls and all(
            call["arguments_valid_json"] and call["schema_valid"] for call in target_calls
        ):
            return _probe(
                "passed",
                f"{format_name} 格式被接受，模型按要求调用了 {TARGET_FORCED_TOOL}。",
                format_used=format_name,
                formats_tried=tried,
                finish_reason=described["finish_reason"],
                tool_calls=described["tool_calls"],
            )
        if names:
            return _probe(
                "failed",
                f"API 接受了 {format_name}，但返回的是 {names} 而非 {TARGET_FORCED_TOOL}。",
                format_used=format_name,
                formats_tried=tried,
                error_category="tool_choice_ignored",
                finish_reason=described["finish_reason"],
                tool_calls=described["tool_calls"],
            )
        return _probe(
            "failed",
            f"API 接受了 {format_name}，但响应中没有任何 tool_calls。",
            format_used=format_name,
            formats_tried=tried,
            error_category="tool_choice_ignored",
            finish_reason=described["finish_reason"],
            content_preview=described["content_preview"],
        )

    categories = {item.get("error_category") for item in tried}
    param_only = categories <= {"api_param_incompatible", "capability_rejected"}
    return _probe(
        "failed",
        "所有 tool_choice 结构都被 API 拒绝，属于参数兼容性问题，不等于模型不具备工具调用能力。",
        formats_tried=tried,
        error_category="api_param_incompatible" if param_only else "mixed",
    )


# ----------------------------------------------------------------------
# 探测 3：多轮工具回传
# ----------------------------------------------------------------------
async def probe_multi_turn(service: ModelService) -> dict[str, Any]:
    """第一轮取 tool_calls，本地执行，第二轮按 role=tool 回传完整历史。"""
    try:
        first = await service.chat(
            [ChatMessage.user(PARALLEL_PROMPT)],
            tools=list(TOOL_SPECS),
            tool_choice="auto",
            temperature=0.0,
            max_tokens=512,
        )
    except ProviderError as exc:
        record = _failure_record(1, exc, stage="round1")
        return _probe(
            "failed",
            "第一轮请求失败，未进入回传环节。",
            round1=record,
            error_category=record["error_category"],
        )
    except Exception as exc:
        record = _failure_record(1, exc, stage="round1")
        return _probe("failed", "探针自身异常。", round1=record, error_category="local_probe_bug")

    round1 = describe_result(first)
    if not first.tool_calls:
        return _probe(
            "inconclusive",
            "第一轮没有返回任何 tool_calls，无法验证回传链路。",
            round1=round1,
        )

    executions = [execute_tool_call(call) for call in first.tool_calls]
    ids_match = all(
        execution.tool_call_id == call.id
        for execution, call in zip(executions, first.tool_calls, strict=True)
    )

    tool_messages: list[ChatMessage] = []
    for execution in executions:
        payload = execution.result if execution.ok else {"error": execution.error}
        tool_messages.append(
            ChatMessage.tool(
                json.dumps(payload, ensure_ascii=False),
                tool_call_id=execution.tool_call_id,
            )
        )

    history = [
        ChatMessage.user(PARALLEL_PROMPT),
        ChatMessage.assistant(first.content, tool_calls=first.tool_calls),
        *tool_messages,
    ]

    try:
        second = await service.chat(history, temperature=0.0, max_tokens=512)
    except ProviderError as exc:
        record = _failure_record(1, exc, stage="round2")
        return _probe(
            "failed",
            "第二轮回传请求被拒绝，工具结果未能送达模型。",
            round1=round1,
            executions=[item.to_dict() for item in executions],
            tool_call_ids_match=ids_match,
            round2=record,
            error_category=record["error_category"],
        )
    except Exception as exc:
        record = _failure_record(1, exc, stage="round2")
        return _probe(
            "failed",
            "探针自身异常。",
            round1=round1,
            executions=[item.to_dict() for item in executions],
            round2=record,
            error_category="local_probe_bug",
        )

    content = second.content or ""
    references = any(token in content for token in _TOKEN_VARIANTS)
    round2 = {
        "http_ok": True,
        "http_status": 200,
        "finish_reason": second.finish_reason,
        "content_preview": scrub(_truncate(content)),
        "references_tool_results": references,
    }
    if not content.strip():
        return _probe(
            "failed",
            "第二轮返回空内容，未能确认模型读到了工具结果。",
            round1=round1,
            executions=[item.to_dict() for item in executions],
            tool_call_ids_match=ids_match,
            round2=round2,
            error_category="empty_final_answer",
        )
    if not references:
        return _probe(
            "inconclusive",
            "第二轮有回答，但未引用模拟结果中的任何值，无法确认其读取了工具输出。",
            round1=round1,
            executions=[item.to_dict() for item in executions],
            tool_call_ids_match=ids_match,
            round2=round2,
        )
    return _probe(
        "passed",
        "模型在第二轮读到了 role=tool 的结果并据此作答。",
        round1=round1,
        executions=[item.to_dict() for item in executions],
        tool_call_ids_match=ids_match,
        round2=round2,
    )


# ----------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------
def build_report(
    config: ResolvedLLMConfig,
    *,
    parallel: dict[str, Any],
    forced: dict[str, Any],
    multi_turn: dict[str, Any],
) -> dict[str, Any]:
    probes = {
        "parallel_tool_calls": parallel,
        "forced_tool_choice": forced,
        "multi_turn_roundtrip": multi_turn,
    }
    summary: dict[str, list[str]] = {
        "passed": [],
        "failed": [],
        "inconclusive": [],
        "not_run": [],
    }
    for name, payload in probes.items():
        summary[payload["status"]].append(name)

    return {
        "schema_version": 1,
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "provider": config.provider,
        "dialect": config.dialect,
        "model": config.model,
        "base_url": config.base_url,
        "api_key_configured": bool(config.api_key),
        "python_version": platform.python_version(),
        "probes": probes,
        "summary": summary,
    }


def write_report(report: dict[str, Any], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    target.write_text(text + "\n", encoding="utf-8")
    return target


async def run_probe(config: ResolvedLLMConfig, *, parallel_attempts: int = 3) -> dict[str, Any]:
    async with ModelService(config) as service:
        parallel = await probe_parallel_calls(service, attempts=parallel_attempts)
        forced = await probe_forced_tool_choice(service)
        multi_turn = await probe_multi_turn(service)
    return build_report(config, parallel=parallel, forced=forced, multi_turn=multi_turn)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m researchpilot.probes.tool_orchestration",
        description="阶段二前置探测：并行工具调用 / 强制 tool_choice / 多轮工具回传",
    )
    parser.add_argument(
        "--out",
        default="reports/tool_orchestration_probe.json",
        help="报告输出路径",
    )
    parser.add_argument("--env-file", default=None, help="指定 .env 路径")
    parser.add_argument("--parallel-attempts", type=int, default=3, help="并行探测最大尝试次数")
    parser.add_argument("--verbose", action="store_true", help="输出 httpx 请求日志")
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and not stream.isatty():
            with contextlib.suppress(AttributeError, ValueError):
                stream.reconfigure(encoding="utf-8")

    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        config = load_settings(args.env_file).resolve()
    except ConfigError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    report = asyncio.run(run_probe(config, parallel_attempts=args.parallel_attempts))
    path = write_report(report, args.out)

    summary = report["summary"]
    for name in ("parallel_tool_calls", "forced_tool_choice", "multi_turn_roundtrip"):
        payload = report["probes"][name]
        print(f"{name:<24} {payload['status']:<13} {payload['note']}")
    print(f"report: {path}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
