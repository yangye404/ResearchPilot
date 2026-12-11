"""模型接入层（阶段一）。"""

from __future__ import annotations

from researchpilot.llm.echo import EchoProvider
from researchpilot.llm.openai_compatible import OpenAICompatibleProvider
from researchpilot.llm.provider import LLMProvider, ProviderCapabilities
from researchpilot.llm.registry import DIALECTS, build_provider, register_dialect
from researchpilot.llm.service import (
    HealthReport,
    ModelService,
    ToolCallingProbe,
    run_health_check,
    run_tool_calling_probe,
)
from researchpilot.llm.types import (
    ChatMessage,
    ChatResult,
    Role,
    ToolCall,
    ToolSpec,
    Usage,
)

__all__ = [
    "DIALECTS",
    "ChatMessage",
    "ChatResult",
    "EchoProvider",
    "HealthReport",
    "LLMProvider",
    "ModelService",
    "OpenAICompatibleProvider",
    "ProviderCapabilities",
    "Role",
    "ToolCall",
    "ToolCallingProbe",
    "ToolSpec",
    "Usage",
    "build_provider",
    "register_dialect",
    "run_health_check",
    "run_tool_calling_probe",
]
