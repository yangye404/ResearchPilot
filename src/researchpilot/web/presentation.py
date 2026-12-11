"""UI 展示所需的纯函数。

这些函数只把后端真实状态翻译成中文标签，不推断未返回的核验结论。
"""

from __future__ import annotations

from collections.abc import MutableMapping
from typing import Any

from researchpilot.findings import (
    CITATION_VERDICT_LABELS,
    CLAIM_STATUS_LABELS,
    CLAIM_VERDICT_LABELS,
    PENDING_VERDICT_LABEL,
    ResearchFindings,
)

_TASK_STATUS = {
    "running": ("运行中", "running"),
    "completed": ("已完成", "passed"),
    "failed": ("失败", "failed"),
    "timed_out": ("已超时", "failed"),
    "interrupted": ("已中断", "pending"),
    "unknown": ("状态未知", "pending"),
}

_PDF_STATUS = {
    "not_requested": ("未请求全文", "muted"),
    "not_available": ("没有可用 PDF", "pending"),
    "download_failed": ("PDF 下载失败", "failed"),
    "parse_failed": ("PDF 解析失败", "failed"),
    "empty_text": ("PDF 无可提取文本", "pending"),
    "fetched": ("PDF 已获取，尚未解析", "pending"),
    "parsed": ("全文已解析", "passed"),
}

_CLAIM_STATUS_TONES = {
    "supported": "passed",
    "inferred": "pending",
    "unknown": "muted",
}

_CLAIM_VERDICT_TONES = {
    "verified": "passed",
    "invalid_citation": "failed",
    "mismatched": "failed",
    "insufficient_evidence": "failed",
    "unsupported": "failed",
    "needs_human_review": "pending",
    "acknowledged_unknown": "muted",
}

_CITATION_VERDICT_TONES = {
    "invalid": "failed",
    "mismatched": "failed",
    "needs_review": "pending",
    "verified": "passed",
}

PENDING_SUBMISSION_KEY = "pending_research_request"


def task_status_display(status: str) -> tuple[str, str]:
    """返回 ``(中文标签, 视觉状态)``。"""
    return _TASK_STATUS.get(status, (status or "状态未知", "pending"))


def pdf_status_display(
    fulltext_status: dict[str, Any] | None,
    paper_id: str,
) -> tuple[str, str]:
    item = (fulltext_status or {}).get(paper_id)
    if not isinstance(item, dict):
        return "无全文状态记录", "muted"
    status = str(item.get("status") or "")
    label, tone = _PDF_STATUS.get(status, (status or "状态未知", "pending"))
    if status == "parsed":
        pages = int(item.get("page_count") or 0)
        paragraphs = int(item.get("paragraph_count") or 0)
        return f"{label}（{pages} 页 / {paragraphs} 段）", tone
    message = str(item.get("message") or "").strip()
    return (f"{label}：{message}" if message else label), tone


def verification_overview(state: ResearchFindings | dict[str, Any]) -> dict[str, Any]:
    """只读取已有的机器核验结果，不把缺失或待复核状态升级为通过。"""
    if isinstance(state, ResearchFindings):
        value = state.verification.model_dump(mode="json") if state.verification else None
    else:
        value = state.get("verification_result")
    if not isinstance(value, dict) or "passed" not in value:
        return {
            "status": "not_run",
            "label": "未执行证据核验",
            "tone": "pending",
            "summary": "本次结果中没有证据核验记录，不能视为通过。",
        }
    passed = value.get("passed") is True
    return {
        "status": "machine_passed" if passed else "machine_failed",
        "label": "机器核验通过" if passed else "机器核验未通过",
        "tone": "passed" if passed else "failed",
        "summary": str(
            value.get("verification_summary")
            or ("已有机器核验结果。" if passed else "机器核验未通过，请查看问题清单。")
        ),
        "scope": str(value.get("scope") or ""),
        "retry_recommended": bool(value.get("retry_recommended")),
    }


def citation_status(
    verification: dict[str, Any] | None,
    anchor: str,
) -> tuple[str, str]:
    """返回具体证据锚点的核验状态。缺失记录保持“待核验”。"""
    if not isinstance(verification, dict):
        return citation_verdict_display(None)
    for verdict in _CITATION_VERDICT_TONES:
        for item in verification.get(f"{verdict}_citations") or []:
            if isinstance(item, dict) and str(item.get("anchor") or "") == anchor:
                return citation_verdict_display(verdict)
    return citation_verdict_display(None)


def citation_verdict_display(verdict: str | None) -> tuple[str, str]:
    value = verdict or ""
    return (
        CITATION_VERDICT_LABELS.get(value, PENDING_VERDICT_LABEL),
        _CITATION_VERDICT_TONES.get(value, "pending"),
    )


def claim_status_display(status: str) -> tuple[str, str]:
    return (
        CLAIM_STATUS_LABELS.get(status, status or "状态未知"),
        _CLAIM_STATUS_TONES.get(status, "pending"),
    )


def claim_verdict_display(verdict: str) -> tuple[str, str]:
    return (
        CLAIM_VERDICT_LABELS.get(verdict, verdict or "状态未知"),
        _CLAIM_VERDICT_TONES.get(verdict, "pending"),
    )


def claim_verification_lookup(verification: dict[str, Any] | None) -> dict[tuple[str, str], dict]:
    if not isinstance(verification, dict):
        return {}
    return {
        (str(item.get("paper_id") or ""), str(item.get("claim_id") or "")): item
        for item in verification.get("claim_verifications") or []
        if isinstance(item, dict)
    }


def queue_pending_submission(
    session_state: MutableMapping[str, Any],
    request: dict[str, Any],
) -> bool:
    """只接受一次待执行请求；已有待执行请求时不重复入队。"""
    if PENDING_SUBMISSION_KEY in session_state:
        return False
    session_state[PENDING_SUBMISSION_KEY] = dict(request)
    return True


def pop_pending_submission(
    session_state: MutableMapping[str, Any],
) -> dict[str, Any] | None:
    """消费待执行请求。第二次调用返回 ``None``，页面刷新不会重复运行。"""
    value = session_state.pop(PENDING_SUBMISSION_KEY, None)
    return dict(value) if isinstance(value, dict) else None


def safe_http_url(value: Any) -> str | None:
    text = str(value or "").strip()
    return text if text.startswith(("https://", "http://")) else None


__all__ = [
    "PENDING_SUBMISSION_KEY",
    "citation_status",
    "citation_verdict_display",
    "claim_status_display",
    "claim_verdict_display",
    "claim_verification_lookup",
    "pdf_status_display",
    "pop_pending_submission",
    "queue_pending_submission",
    "safe_http_url",
    "task_status_display",
    "verification_overview",
]
