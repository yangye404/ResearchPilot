"""集中式配置模块。

设计动机：

1. **单一事实来源**：所有运行期配置都经由 ``Settings`` 解析，业务代码不再直接读
   ``os.environ``。这样配置项的默认值、校验规则和报错文案只有一个地方需要维护。
2. **分层覆盖**：解析优先级为 ``显式构造参数 / 环境变量 > .env 文件 > Provider 预设``。
   预设只负责“让用户少填几行”（Base URL、默认模型名、约定密钥变量名），
   用户可以随时用显式配置覆盖，不需要改代码。
3. **密钥不落代码、不进日志**：API Key 在 ``Settings`` 中用 ``SecretStr`` 承载，
   ``repr`` / ``str`` / 日志都不会泄漏明文；只有解析为 ``ResolvedLLMConfig`` 后
   才以明文存在于内存，且该字段标记 ``repr=False``。
4. **快速失败**：配置非法时在启动阶段抛出带修复建议的 ``ConfigError``，
   而不是等到第一次调用模型才失败。
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from researchpilot.errors import ConfigError, UnknownProviderError

ENV_PREFIX = "RESEARCHPILOT_"

# 若用户是直接复制 .env.example 得到 .env，这些占位值应当被视为“未配置”，
# 否则会在第一次真实调用时得到一个语义模糊的 401。
PLACEHOLDER_API_KEYS = frozenset(
    {
        "",
        "changeme",
        "placeholder",
        "sk-xxx",
        "sk-xxxxxxxx",
        "your-api-key",
        "your-api-key-here",
        "your_api_key_here",
    }
)


@dataclass(frozen=True, slots=True)
class ProviderPreset:
    """某个供应商的静态预设。

    ``documented_*`` 字段来自供应商公开文档，属于**声明式提示**，
    不是运行时探测结果；真实能力以 ``ModelService.probe_tool_calling()`` 为准。
    """

    name: str
    dialect: str
    base_url: str | None = None
    default_model: str | None = None
    api_key_envs: tuple[str, ...] = ()
    requires_api_key: bool = True
    #: 是否需要 HTTP 端点。离线替身 provider 不需要，因此不强制要求 Base URL。
    requires_base_url: bool = True
    documented_supports_tools: bool | None = None
    documented_supports_parallel_tool_calls: bool | None = None
    notes: str = ""


_OPENAI_COMPATIBLE = "openai_compatible"

PRESETS: Mapping[str, ProviderPreset] = {
    # ---- 离线替身：无网络、无密钥，仅用于本地联调与自动化测试 ----
    "echo": ProviderPreset(
        name="echo",
        dialect="echo",
        default_model="echo-1",
        requires_api_key=False,
        requires_base_url=False,
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=True,
        notes="离线替身 provider，返回确定性结果，不代表任何真实模型的能力。",
    ),
    # ---- OpenAI 兼容方言的托管供应商 ----
    "openai": ProviderPreset(
        name="openai",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_envs=("OPENAI_API_KEY",),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=True,
        notes="官方 OpenAI Chat Completions 接口。",
    ),
    "deepseek": ProviderPreset(
        name="deepseek",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://api.deepseek.com/v1",
        default_model="deepseek-chat",
        api_key_envs=("DEEPSEEK_API_KEY",),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=False,
        notes="OpenAI 兼容；函数调用为文档声明能力，需用 probe-tools 实测。",
    ),
    "dashscope": ProviderPreset(
        name="dashscope",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        default_model="qwen-plus",
        api_key_envs=("DASHSCOPE_API_KEY", "QWEN_API_KEY"),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=True,
        notes="阿里云百炼 OpenAI 兼容模式。",
    ),
    "moonshot": ProviderPreset(
        name="moonshot",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://api.moonshot.cn/v1",
        default_model="moonshot-v1-8k",
        api_key_envs=("MOONSHOT_API_KEY", "KIMI_API_KEY"),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=False,
        notes="月之暗面 OpenAI 兼容接口。",
    ),
    "zhipu": ProviderPreset(
        name="zhipu",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://open.bigmodel.cn/api/paas/v4",
        default_model="glm-4-plus",
        api_key_envs=("ZHIPUAI_API_KEY", "ZHIPU_API_KEY", "GLM_API_KEY"),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=False,
        notes="智谱 GLM v4 接口。",
    ),
    "openrouter": ProviderPreset(
        name="openrouter",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://openrouter.ai/api/v1",
        default_model=None,
        api_key_envs=("OPENROUTER_API_KEY",),
        documented_supports_tools=None,
        documented_supports_parallel_tool_calls=None,
        notes="聚合网关，模型名必须显式指定（如 openai/gpt-4o-mini）；能力随上游模型变化。",
    ),
    "siliconflow": ProviderPreset(
        name="siliconflow",
        dialect=_OPENAI_COMPATIBLE,
        base_url="https://api.siliconflow.cn/v1",
        default_model="Qwen/Qwen2.5-7B-Instruct",
        api_key_envs=("SILICONFLOW_API_KEY",),
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=False,
        notes="硅基流动，模型名必须带命名空间前缀。",
    ),
    # ---- 本地部署：通常不需要密钥 ----
    "ollama": ProviderPreset(
        name="ollama",
        dialect=_OPENAI_COMPATIBLE,
        base_url="http://localhost:11434/v1",
        default_model="qwen2.5:7b",
        requires_api_key=False,
        documented_supports_tools=True,
        documented_supports_parallel_tool_calls=False,
        notes="Ollama 的 OpenAI 兼容端点；工具调用能力取决于具体本地模型。",
    ),
    "vllm": ProviderPreset(
        name="vllm",
        dialect=_OPENAI_COMPATIBLE,
        base_url="http://localhost:8000/v1",
        default_model=None,
        requires_api_key=False,
        documented_supports_tools=None,
        notes="自建 vLLM 服务；模型名必须显式指定，需确认所用模型模板支持 tool 协议。",
    ),
    # ---- 兜底：任意 OpenAI 兼容网关 ----
    "openai-compatible": ProviderPreset(
        name="openai-compatible",
        dialect=_OPENAI_COMPATIBLE,
        base_url=None,
        default_model=None,
        requires_api_key=False,
        documented_supports_tools=None,
        documented_supports_parallel_tool_calls=None,
        notes="需要显式提供 RESEARCHPILOT_BASE_URL 与 RESEARCHPILOT_MODEL。",
    ),
}


@dataclass(frozen=True, slots=True)
class ResolvedLLMConfig:
    """解析完成、可直接驱动 Provider 的配置。

    ``api_key`` 使用 ``repr=False``：即使整个对象被打印或在异常栈里出现，
    也不会泄漏明文密钥。
    """

    provider: str
    dialect: str
    model: str
    base_url: str | None
    api_key: str | None = field(default=None, repr=False)
    timeout_s: float = 60.0
    connect_timeout_s: float = 10.0
    max_retries: int = 2
    temperature: float = 0.0
    max_tokens: int | None = None
    documented_supports_tools: bool | None = None
    documented_supports_parallel_tool_calls: bool | None = None

    @property
    def preset(self) -> ProviderPreset:
        return PRESETS[self.provider]

    def redacted(self) -> dict[str, Any]:
        """返回可安全写入日志/终端的配置快照。"""
        return {
            "provider": self.provider,
            "dialect": self.dialect,
            "model": self.model,
            "base_url": self.base_url,
            "api_key": "***set***" if self.api_key else None,
            "timeout_s": self.timeout_s,
            "connect_timeout_s": self.connect_timeout_s,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "documented_supports_tools": self.documented_supports_tools,
        }


class Settings(BaseSettings):
    """扁平化的集中配置。

    所有字段都可通过 ``RESEARCHPILOT_<FIELD>`` 环境变量覆盖；
    未指定 ``env_file`` 时默认读取当前工作目录下的 ``.env``。
    """

    model_config = SettingsConfigDict(
        env_prefix=ENV_PREFIX,
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    provider: str = "deepseek"
    api_key: SecretStr | None = None
    base_url: str | None = None
    model: str | None = None
    timeout_s: float = Field(default=60.0, gt=0, le=3600)
    connect_timeout_s: float = Field(default=10.0, gt=0, le=600)
    max_retries: int = Field(default=2, ge=0, le=10)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    allow_missing_api_key: bool = False
    enable_live_tests: bool = False
    log_level: str = "INFO"

    # ---- 论文检索（阶段三 A）----
    paper_source: str = "mock"
    arxiv_timeout_s: float = Field(default=30.0, gt=0, le=300)
    arxiv_max_retries: int = Field(default=2, ge=0, le=5)
    arxiv_min_interval_s: float = Field(default=3.0, ge=0, le=60)
    arxiv_max_results: int = Field(default=20, ge=1, le=100)

    # ---- 全文获取（阶段三 B）----
    fulltext_mode: str = "auto"
    fulltext_max_papers: int = Field(default=5, ge=1, le=20)
    pdf_cache_dir: str = "data/pdf_cache"
    pdf_timeout_s: float = Field(default=30.0, gt=0, le=300)
    pdf_max_mb: float = Field(default=20.0, gt=0, le=200)
    pdf_max_retries: int = Field(default=2, ge=0, le=5)

    # ---- 语义检索（阶段四 A）----
    retrieval_mode: str = "keyword"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    index_dir: str = "data/index"
    rrf_k: int = Field(default=60, ge=0, le=1000)
    retrieval_candidate_k: int = Field(default=20, ge=1, le=1000)

    @field_validator("provider")
    @classmethod
    def _normalize_provider(cls, value: str) -> str:
        return value.strip().lower()

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        normalized = value.strip().upper()
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG", "NOTSET"}
        if normalized not in allowed:
            raise ValueError(f"log_level 必须是 {sorted(allowed)} 之一，当前为 {value!r}")
        return normalized

    @field_validator("paper_source")
    @classmethod
    def _normalize_paper_source(cls, value: str) -> str:
        normalized = value.strip().lower()
        allowed = {"mock", "arxiv"}
        if normalized not in allowed:
            raise ValueError(f"paper_source 必须是 {sorted(allowed)} 之一，当前为 {value!r}")
        return normalized

    @field_validator("fulltext_mode")
    @classmethod
    def _normalize_fulltext_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        allowed = {"off", "auto"}
        if normalized not in allowed:
            raise ValueError(f"fulltext_mode 必须是 {sorted(allowed)} 之一，当前为 {value!r}")
        return normalized

    @field_validator("retrieval_mode")
    @classmethod
    def _normalize_retrieval_mode(cls, value: str) -> str:
        normalized = value.strip().lower()
        allowed = {"keyword", "vector", "bm25", "hybrid"}
        if normalized not in allowed:
            raise ValueError(f"retrieval_mode 必须是 {sorted(allowed)} 之一，当前为 {value!r}")
        return normalized

    @field_validator("base_url", "model")
    @classmethod
    def _strip_or_none(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    # ------------------------------------------------------------------
    # 解析
    # ------------------------------------------------------------------
    def preset(self) -> ProviderPreset:
        try:
            return PRESETS[self.provider]
        except KeyError:
            known = ", ".join(sorted(PRESETS))
            raise UnknownProviderError(
                f"未知的模型供应商 {self.provider!r}。可选值：{known}。"
                f"如需自定义网关，请使用 RESEARCHPILOT_PROVIDER=openai-compatible。"
            ) from None

    def resolve(self, environ: Mapping[str, str] | None = None) -> ResolvedLLMConfig:
        """把 Settings 与 Provider 预设合并成运行时配置，并做快速失败校验。"""
        preset = self.preset()
        env = os.environ if environ is None else environ

        api_key = self._resolved_api_key(preset, env)
        base_url = self.base_url or preset.base_url
        model = self.model or preset.default_model

        if not model:
            raise ConfigError(
                f"供应商 {self.provider!r} 没有默认模型，请显式设置 "
                f"{ENV_PREFIX}MODEL（例如 RESEARCHPILOT_MODEL=<model-name>）。"
            )
        if not base_url and preset.requires_base_url:
            raise ConfigError(
                f"供应商 {self.provider!r} 没有预设 Base URL，请显式设置 "
                f"{ENV_PREFIX}BASE_URL（OpenAI 兼容根地址，例如 https://host/v1）。"
            )
        if preset.requires_api_key and not api_key and not self.allow_missing_api_key:
            candidates = " 或 ".join(preset.api_key_envs) or "（无约定变量）"
            raise ConfigError(
                f"供应商 {self.provider!r} 需要 API Key，但未找到。请设置 "
                f"{ENV_PREFIX}API_KEY 或 {candidates}；"
                f"本地联调可改用 RESEARCHPILOT_PROVIDER=echo。"
            )

        return ResolvedLLMConfig(
            provider=self.provider,
            dialect=preset.dialect,
            model=model,
            base_url=base_url,
            api_key=api_key,
            timeout_s=self.timeout_s,
            connect_timeout_s=self.connect_timeout_s,
            max_retries=self.max_retries,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            documented_supports_tools=preset.documented_supports_tools,
            documented_supports_parallel_tool_calls=(
                preset.documented_supports_parallel_tool_calls
            ),
        )

    def _resolved_api_key(self, preset: ProviderPreset, environ: Mapping[str, str]) -> str | None:
        """显式配置优先，其次回退到供应商约定环境变量。"""
        explicit = self.api_key.get_secret_value().strip() if self.api_key else ""
        if explicit and explicit.lower() not in PLACEHOLDER_API_KEYS:
            return explicit
        for name in preset.api_key_envs:
            candidate = (environ.get(name) or "").strip()
            if candidate and candidate.lower() not in PLACEHOLDER_API_KEYS:
                return candidate
        return None


def load_settings(
    env_file: str | Path | None = None,
    **overrides: Any,
) -> Settings:
    """构造 ``Settings``。

    ``env_file=None`` 时沿用默认的 ``.env``；测试可以传入临时路径以隔离真实环境。
    """
    if env_file is None:
        return Settings(**overrides)
    return Settings(_env_file=env_file, **overrides)


_CACHED_SETTINGS: Settings | None = None


def get_settings(*, refresh: bool = False, env_file: str | Path | None = None) -> Settings:
    """进程内缓存的配置访问入口。

    缓存是为了避免在每次请求时重复解析 ``.env``；测试应当直接构造
    ``Settings`` 或调用 ``refresh=True``，不要把全局缓存当成隐式依赖。
    """
    global _CACHED_SETTINGS
    if refresh or _CACHED_SETTINGS is None:
        _CACHED_SETTINGS = load_settings(env_file)
    return _CACHED_SETTINGS
