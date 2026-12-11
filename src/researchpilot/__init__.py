"""ResearchPilot —— 基于工具调用与混合检索的智能科研研究 Agent。

阶段一（当前）：环境、配置与模型接入。
本包目前只包含配置层与模型接入层，不包含 Agent 编排与检索能力。
"""

from __future__ import annotations

from researchpilot.config import (
    PRESETS,
    ProviderPreset,
    ResolvedLLMConfig,
    Settings,
    get_settings,
    load_settings,
)
from researchpilot.errors import (
    CapabilityNotSupportedError,
    ConfigError,
    ProviderAuthError,
    ProviderError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderTimeoutError,
    ResearchPilotError,
    UnknownProviderError,
)
from researchpilot.llm import (
    ChatMessage,
    ChatResult,
    HealthReport,
    LLMProvider,
    ModelService,
    ProviderCapabilities,
    Role,
    ToolCall,
    ToolCallingProbe,
    ToolSpec,
    Usage,
    build_provider,
)

__all__ = [
    "PRESETS",
    "CapabilityNotSupportedError",
    "ChatMessage",
    "ChatResult",
    "ConfigError",
    "HealthReport",
    "LLMProvider",
    "ModelService",
    "ProviderAuthError",
    "ProviderCapabilities",
    "ProviderError",
    "ProviderPreset",
    "ProviderRateLimitError",
    "ProviderResponseError",
    "ProviderTimeoutError",
    "ResearchPilotError",
    "ResolvedLLMConfig",
    "Role",
    "Settings",
    "ToolCall",
    "ToolCallingProbe",
    "ToolSpec",
    "UnknownProviderError",
    "Usage",
    "__version__",
    "build_provider",
    "get_settings",
    "load_settings",
]

__version__ = "0.1.0"
