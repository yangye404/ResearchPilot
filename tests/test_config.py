"""配置加载与校验的测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from researchpilot.config import (
    PLACEHOLDER_API_KEYS,
    PRESETS,
    ResolvedLLMConfig,
    load_settings,
)
from researchpilot.errors import ConfigError, UnknownProviderError


class TestDefaults:
    def test_defaults_are_stable(self, settings_factory):
        settings = settings_factory()
        assert settings.provider == "deepseek"
        assert settings.timeout_s == 60.0
        assert settings.connect_timeout_s == 10.0
        assert settings.max_retries == 2
        assert settings.temperature == 0.0
        assert settings.api_key is None
        assert settings.enable_live_tests is False

    def test_there_is_always_an_offline_provider_available(self):
        assert "echo" in PRESETS
        assert PRESETS["echo"].requires_api_key is False


class TestEnvOverrides:
    def test_environment_variables_override_defaults(self, monkeypatch, settings_factory):
        monkeypatch.setenv("RESEARCHPILOT_PROVIDER", "echo")
        monkeypatch.setenv("RESEARCHPILOT_TIMEOUT_S", "12.5")
        monkeypatch.setenv("RESEARCHPILOT_MAX_RETRIES", "0")

        settings = settings_factory()

        assert settings.provider == "echo"
        assert settings.timeout_s == 12.5
        assert settings.max_retries == 0

    def test_dotenv_file_is_loaded(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text(
            "RESEARCHPILOT_PROVIDER=echo\n"
            "RESEARCHPILOT_MODEL=echo-from-dotenv\n"
            "RESEARCHPILOT_TEMPERATURE=0.3\n",
            encoding="utf-8",
        )

        settings = load_settings(env_file)

        assert settings.provider == "echo"
        assert settings.model == "echo-from-dotenv"
        assert settings.temperature == 0.3

    def test_explicit_argument_beats_dotenv(self, tmp_path):
        env_file = tmp_path / ".env"
        env_file.write_text("RESEARCHPILOT_PROVIDER=echo\n", encoding="utf-8")

        settings = load_settings(env_file, provider="openai")

        assert settings.provider == "openai"

    def test_provider_conventional_env_var_is_used_as_fallback(self, monkeypatch, settings_factory):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-deepseek-fake")
        config = settings_factory(provider="deepseek").resolve()
        assert config.api_key == "sk-deepseek-fake"

    def test_explicit_api_key_beats_conventional_var(self, monkeypatch, settings_factory):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-from-env")
        config = settings_factory(provider="deepseek", api_key="sk-explicit").resolve()
        assert config.api_key == "sk-explicit"


class TestValidation:
    def test_unknown_provider_raises_with_actionable_message(self, settings_factory):
        with pytest.raises(UnknownProviderError) as excinfo:
            settings_factory(provider="not-a-provider").resolve()
        message = str(excinfo.value)
        assert "not-a-provider" in message
        assert "openai-compatible" in message

    def test_missing_api_key_fails_fast(self, settings_factory):
        with pytest.raises(ConfigError) as excinfo:
            settings_factory(provider="openai").resolve()
        message = str(excinfo.value)
        assert "OPENAI_API_KEY" in message
        assert "echo" in message

    def test_missing_api_key_can_be_allowed_for_offline_development(self, settings_factory):
        config = settings_factory(provider="openai", allow_missing_api_key=True).resolve()
        assert config.api_key is None

    def test_placeholder_api_key_is_treated_as_missing(self, settings_factory):
        placeholder = sorted(PLACEHOLDER_API_KEYS - {""})[0]
        with pytest.raises(ConfigError):
            settings_factory(provider="openai", api_key=placeholder).resolve()

    def test_provider_without_default_model_requires_explicit_model(self, settings_factory):
        with pytest.raises(ConfigError) as excinfo:
            settings_factory(provider="vllm").resolve()
        assert "RESEARCHPILOT_MODEL" in str(excinfo.value)

    def test_provider_without_preset_base_url_requires_explicit_base_url(self, settings_factory):
        with pytest.raises(ConfigError) as excinfo:
            settings_factory(provider="openai-compatible", model="m").resolve()
        assert "RESEARCHPILOT_BASE_URL" in str(excinfo.value)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("timeout_s", 0),
            ("timeout_s", -1),
            ("connect_timeout_s", 0),
            ("max_retries", -1),
            ("temperature", 3.0),
            ("max_tokens", 0),
        ],
    )
    def test_out_of_range_values_are_rejected(self, settings_factory, field, value):
        with pytest.raises(ValidationError):
            settings_factory(**{field: value})

    def test_invalid_log_level_is_rejected(self, settings_factory):
        with pytest.raises(ValidationError):
            settings_factory(log_level="chatty")


class TestPresetResolution:
    def test_preset_fills_base_url_and_model(self, settings_factory):
        config = settings_factory(provider="deepseek", api_key="sk-fake").resolve()
        assert config.base_url == "https://api.deepseek.com/v1"
        assert config.model == "deepseek-chat"
        assert config.dialect == "openai_compatible"

    def test_explicit_values_override_preset(self, settings_factory):
        config = settings_factory(
            provider="deepseek",
            api_key="sk-fake",
            base_url="https://gateway.internal/v1",
            model="deepseek-reasoner",
        ).resolve()
        assert config.base_url == "https://gateway.internal/v1"
        assert config.model == "deepseek-reasoner"

    def test_local_ollama_needs_no_api_key(self, settings_factory):
        config = settings_factory(provider="ollama").resolve()
        assert config.api_key is None
        assert config.base_url == "http://localhost:11434/v1"

    def test_tool_support_flags_are_marked_as_documented_not_verified(self, settings_factory):
        config = settings_factory(provider="deepseek", api_key="sk-fake").resolve()
        # 预设里的布尔值只是文档声明；真实结论必须来自 probe_tool_calling()
        assert config.documented_supports_tools is True


class TestSecretHandling:
    SECRET = "sk-super-secret-value-12345"

    def test_secret_is_masked_in_settings_repr(self, settings_factory):
        settings = settings_factory(provider="openai", api_key=self.SECRET)
        assert self.SECRET not in repr(settings)
        assert self.SECRET not in str(settings)
        assert self.SECRET not in str(settings.api_key)

    def test_secret_is_hidden_in_resolved_config_repr(self, settings_factory):
        config = settings_factory(provider="openai", api_key=self.SECRET).resolve()
        assert self.SECRET not in repr(config)
        assert config.api_key == self.SECRET  # 运行时仍可用，只是不参与 repr

    def test_redacted_view_never_contains_secret(self):
        config = ResolvedLLMConfig(
            provider="openai",
            dialect="openai_compatible",
            model="m",
            base_url="https://llm.test/v1",
            api_key=self.SECRET,
        )
        assert config.redacted()["api_key"] == "***set***"
        assert self.SECRET not in str(config.redacted())

    def test_redacted_view_marks_absent_key(self):
        config = ResolvedLLMConfig(provider="echo", dialect="echo", model="echo-1", base_url=None)
        assert config.redacted()["api_key"] is None


class TestCaching:
    def test_get_settings_refresh_rebuilds_object(self):
        from researchpilot.config import get_settings

        first = get_settings(refresh=True)
        second = get_settings()
        third = get_settings(refresh=True)
        assert first is second
        assert third is not first
