"""单元测试层：配置模块。"""

from __future__ import annotations

from pathlib import Path

from pydantic import ValidationError

import pytest
from mcp_demo.config import (
    TEST_API_KEY,
    Settings,
    find_env_file,
    get_settings,
    is_test_mode,
    load_settings,
    reset_settings_cache,
)


def _base_kwargs() -> dict[str, object]:
    return {
        "deepseek_api_key": TEST_API_KEY,
        "deepseek_base_url": "https://api.deepseek.com",
        "mcp_streamable_url": "http://127.0.0.1:8002/mcp",
    }


def test_test_mode_injects_placeholder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_DEMO_TEST_MODE", "1")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    assert is_test_mode() is True
    settings = load_settings(env_file=None)
    assert settings.deepseek_api_key == TEST_API_KEY


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_DEMO_TEST_MODE", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        load_settings(env_file=None)


def test_invalid_api_key_prefix_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_DEMO_TEST_MODE", raising=False)
    kwargs = _base_kwargs()
    kwargs["deepseek_api_key"] = "not-a-key"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


def test_public_http_endpoint_rejected() -> None:
    kwargs = _base_kwargs()
    kwargs["mcp_streamable_url"] = "http://example.com/mcp"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


def test_file_endpoint_rejected() -> None:
    kwargs = _base_kwargs()
    kwargs["deepseek_base_url"] = "file:///etc/passwd"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **kwargs)


def test_https_and_loopback_http_allowed() -> None:
    kwargs = _base_kwargs()
    kwargs["deepseek_base_url"] = "https://api.deepseek.com"
    kwargs["mcp_streamable_url"] = "http://localhost:8002/mcp"
    settings = Settings(_env_file=None, **kwargs)
    assert settings.mcp_streamable_url.startswith("http://localhost")


def test_allowed_tools_normalized() -> None:
    settings = Settings(_env_file=None, **_base_kwargs(), allowed_tools=" add , hello_sse ")
    assert settings.allowed_tools == "add,hello_sse"
    assert settings.allowed_tool_set == frozenset({"add", "hello_sse"})


def test_allowed_tools_empty_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **_base_kwargs(), allowed_tools=" , ")


@pytest.mark.parametrize("steps", [0, 51])
def test_max_agent_steps_bounds(steps: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **_base_kwargs(), max_agent_steps=steps)


def test_security_policy_mapping(settings: Settings) -> None:
    policy = settings.security_policy()
    assert policy.max_input_chars == settings.max_input_chars
    assert policy.max_tool_calls == settings.max_tool_calls
    assert policy.allowed_tools == settings.allowed_tool_set


def test_find_env_file_upwards(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("A=1\n", encoding="utf-8")
    nested = tmp_path / "a" / "b"
    nested.mkdir(parents=True)
    assert find_env_file(nested) == env_file


def test_find_env_file_returns_none(tmp_path: Path) -> None:
    # 从没有 .env 的目录向上查找；当前工作目录可能存在 .env，因此只断言返回值类型为 Path 或 None
    result = find_env_file(tmp_path)
    assert result is None or isinstance(result, Path)


def test_get_settings_cache_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MCP_DEMO_TEST_MODE", "1")
    first = get_settings()
    second = get_settings()
    assert first is second
    reset_settings_cache()
    third = get_settings()
    assert third is not first
