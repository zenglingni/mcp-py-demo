"""协议规范层：Server 入口与异常分支。"""

from __future__ import annotations

import pytest

import mcp_demo.server as server_module
from mcp_demo.config import Settings
from mcp_demo.security import SecurityPolicy, SecurityViolationError
from mcp_demo.telemetry import get_metrics


def test_execute_tool_wraps_unexpected_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(server_module, "invoke_tool", boom)
    with pytest.raises(RuntimeError):
        server_module._execute_tool("add", {"a": 1, "b": 2}, SecurityPolicy())
    snapshot = get_metrics().snapshot()
    assert snapshot["counters"]["mcp_server_tool_calls_total{status=error,tool=add}"] == 1


def test_execute_tool_records_security_alert(monkeypatch: pytest.MonkeyPatch) -> None:
    def blocked(*args: object, **kwargs: object) -> object:
        raise SecurityViolationError("PROMPT_INJECTION", "blocked")

    monkeypatch.setattr(server_module, "invoke_tool", blocked)
    with pytest.raises(SecurityViolationError):
        server_module._execute_tool("hello_sse", {"name": "x"}, SecurityPolicy())
    snapshot = get_metrics().snapshot()
    assert snapshot["counters"]["mcp_server_tool_calls_total{status=blocked,tool=hello_sse}"] == 1
    assert snapshot["counters"]["security_alerts_total{code=PROMPT_INJECTION,severity=high}"] == 1


def test_main_starts_uvicorn(monkeypatch: pytest.MonkeyPatch, settings: Settings) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(server_module, "get_settings", lambda: settings)
    monkeypatch.setattr(
        server_module.uvicorn,
        "run",
        lambda app, **kwargs: captured.update({"app": app, **kwargs}),
    )
    server_module.main()
    assert captured["host"] == settings.mcp_server_host
    assert captured["port"] == settings.mcp_server_port
    assert captured["app"] is not None
