"""CLI 入口测试（离线，走 echo provider）。"""

from __future__ import annotations

import json

import pytest

from researchpilot.__main__ import main


@pytest.fixture(autouse=True)
def use_offline_provider(monkeypatch):
    monkeypatch.setenv("RESEARCHPILOT_PROVIDER", "echo")


class TestConfigCommand:
    def test_config_reports_resolved_values(self, capsys):
        assert main(["config"]) == 0
        out = capsys.readouterr().out
        assert "provider = echo" in out
        assert "model = echo-1" in out

    def test_config_masks_the_api_key(self, capsys, monkeypatch):
        secret = "sk-should-never-appear-in-output"
        monkeypatch.setenv("RESEARCHPILOT_API_KEY", secret)
        assert main(["--json", "config"]) == 0
        out = capsys.readouterr().out
        assert secret not in out
        assert json.loads(out)["api_key"] == "***set***"

    def test_env_file_option_is_accepted_before_and_after_subcommand(self, tmp_path):
        env_file = tmp_path / "custom.env"
        env_file.write_text("RESEARCHPILOT_PROVIDER=echo\n", encoding="utf-8")
        assert main(["--env-file", str(env_file), "config"]) == 0
        assert main(["config", "--env-file", str(env_file)]) == 0

    def test_missing_api_key_exits_with_config_error(self, capsys, monkeypatch):
        monkeypatch.setenv("RESEARCHPILOT_PROVIDER", "openai")
        assert main(["config"]) == 2
        assert "OPENAI_API_KEY" in capsys.readouterr().err


class TestProbeCommand:
    def test_probe_tools_reports_json_offline(self, capsys):
        assert main(["probe-tools", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "supported"
        # 离线替身必须被标注出来，避免被当成真实模型的证据。
        assert payload["synthetic"] is True

    def test_json_flag_is_accepted_before_subcommand(self, capsys):
        assert main(["--json", "health"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["ok"] is True
        assert payload["synthetic"] is True


class TestChatCommand:
    def test_chat_prints_content(self, capsys):
        assert main(["chat", "hello"]) == 0
        assert "echo: hello" in capsys.readouterr().out

    def test_chat_json_includes_finish_reason(self, capsys):
        assert main(["chat", "hello", "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["finish_reason"] == "stop"


def test_research_json_remains_parseable_with_diagnostics(capsys):
    assert main(["research", "smoke detection", "--json", "--show-trace", "--fulltext", "off"]) == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["status"] in {"report_ready", "report_ready_with_issues"}
    assert "执行轨迹" in captured.err
    assert f"status={payload['status']}" in captured.err


@pytest.mark.parametrize(("option", "value"), [("--max-papers", "0"), ("--timeout", "nan")])
def test_research_rejects_invalid_options(option, value, capsys):
    assert main(["research", "smoke detection", "--json", option, value]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "ResearchRequestError" in captured.err


@pytest.mark.parametrize(("mode", "human_review"), [("offline", False), ("live", True)])
def test_real_run_cli_human_review_is_opt_in(mode, human_review, monkeypatch, capsys):
    options = []

    async def fake_run(*args, **kwargs):
        options.append((kwargs["mode"], kwargs["human_review"]))
        return {
            "status": "completed_with_issues",
            "machine_summary": {"question_count": 5},
            "report_path": "real_validation_report.md",
            "machine_verification_path": "machine_verification.json",
            "human_review_template_path": "human_review.pending.json" if human_review else None,
            "human_review_status": "pending" if human_review else "not_requested",
            "metrics_status": "not_computed",
        }

    monkeypatch.setattr("researchpilot.real_validation.run_real_validation", fake_run)
    args = ["real-run", "--dataset", "test-dataset", "--mode", mode]
    if human_review:
        args.append("--human-review")

    assert main(args) == 0
    assert options == [(mode, human_review)]
    report = capsys.readouterr().out
    assert "machine_verification.json" in report
    assert ("human_review.pending.json" in report) is human_review
    assert "human_review=None" not in report
