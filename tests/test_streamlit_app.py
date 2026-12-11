"""Streamlit 页面冒烟测试；页面加载不会调用真实模型。"""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_all_pages_load_without_exceptions():
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    app = AppTest.from_file(entrypoint, default_timeout=60).run()
    assert list(app.exception) == []
    assert app.radio[0].value == "研究工作台"

    for page in ("论文浏览", "研究结果", "报告中心", "系统状态与配置"):
        app.radio[0].set_value(page).run()
        assert list(app.exception) == [], f"{page} 页面出现异常"
