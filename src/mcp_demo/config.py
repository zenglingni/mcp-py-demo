"""类型安全的配置管理。

相比原始实现的三处增强：
1. **延迟构建**：模块导入时不实例化 ``Settings``，避免「只是 import 就因缺 Key 崩溃」；
2. **测试模式**：``MCP_DEMO_TEST_MODE=1`` 时注入占位 Key，CI 零配置可跑，绝不调用真实模型；
3. **地址校验前置**：``deepseek_base_url`` / ``mcp_streamable_url`` 在配置层就经过
   ``security.validate_endpoint``，拒绝明文外发与非法协议，把风险挡在启动阶段。
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .exceptions import SecurityViolationError
from .security import SecurityPolicy, validate_endpoint

# 测试模式占位 Key：只允许在测试模式下出现，绝不能用来发真实请求
TEST_API_KEY = "sk-test-placeholder"

# 支持的测试模式真值，兼容 shell / GitHub Actions 常见写法
_TRUE_VALUES = {"1", "true", "yes", "on"}


def is_test_mode() -> bool:
    """运行时判断是否处于测试模式（每次读取环境变量，便于 monkeypatch）。"""
    return os.getenv("MCP_DEMO_TEST_MODE", "").strip().lower() in _TRUE_VALUES


def find_env_file(start: Path | None = None) -> Path | None:
    """向上查找 ``.env``。

    查找顺序：``start`` 目录 → 其父目录（最多 4 层）→ 当前工作目录。
    这样无论从项目根目录、``src/`` 还是测试子目录运行，都能定位同一份配置。
    """
    base = start or Path(__file__).resolve().parent
    candidates: list[Path] = []
    current = base
    for _ in range(4):
        candidates.append(current / ".env")
        if current.parent == current:  # 到达文件系统根
            break
        current = current.parent
    candidates.append(Path.cwd() / ".env")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


class Settings(BaseSettings):
    """全局配置。

    字段全部带类型与边界约束，非法值在启动/测试收集阶段就会失败，
    而不是运行到一半才暴露。
    """

    model_config = SettingsConfigDict(
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---------------- LLM ----------------
    deepseek_api_key: str = Field(description="DeepSeek API Key，必须以 sk- 开头", repr=False)
    deepseek_base_url: str = Field(default="https://api.deepseek.com", description="OpenAI 兼容接口地址")
    deepseek_model: str = Field(default="deepseek-chat", min_length=1)

    # ---------------- MCP ----------------
    mcp_streamable_url: str = Field(
        default="http://127.0.0.1:8002/mcp",
        description="MCP Streamable-HTTP 地址；http 仅允许回环地址",
    )
    mcp_server_host: str = Field(default="127.0.0.1")
    mcp_server_port: int = Field(default=8002, ge=1, le=65535)

    # ---------------- Agent ----------------
    max_agent_steps: int = Field(default=10, ge=1, le=50, description="ReAct 最大循环步数，防死循环")
    tool_timeout_seconds: float = Field(default=15.0, gt=0, le=120, description="单次工具调用超时")
    allowed_tools: str = Field(default="hello_sse,add", description="允许被 Agent 调用的工具白名单，逗号分隔")

    # ---------------- 安全与资源限制 ----------------
    max_input_chars: int = Field(default=2000, ge=1, le=10000)
    max_tool_output_chars: int = Field(default=4000, ge=1, le=100000)
    max_tool_calls: int = Field(default=20, ge=1, le=200)
    tool_rate_limit_per_minute: int = Field(default=60, ge=1, le=10000)

    # ---------------- 可观测性 ----------------
    trace_file: str = Field(default="", description="设置后每次 Agent 运行会写出 JSONL Trace")

    @field_validator("deepseek_api_key")
    @classmethod
    def _validate_api_key(cls, value: str) -> str:
        """Key 格式校验。

        测试模式只放行占位值；生产模式要求 ``sk-`` 前缀，
        避免把 URL、密码等误配到 Key 字段。
        """
        candidate = (value or "").strip()
        if is_test_mode() and candidate == TEST_API_KEY:
            return candidate
        if not candidate:
            raise ValueError("DEEPSEEK_API_KEY 未配置")
        if not candidate.startswith("sk-"):
            raise ValueError("DEEPSEEK_API_KEY 应以 'sk-' 开头")
        return candidate

    @field_validator("deepseek_base_url", "mcp_streamable_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        """地址安全校验，异常转换成 ValueError 以便 Pydantic 统一收集。"""
        try:
            return validate_endpoint(value)
        except SecurityViolationError as exc:
            raise ValueError(str(exc)) from exc

    @field_validator("allowed_tools")
    @classmethod
    def _validate_allowed_tools(cls, value: str) -> str:
        """白名单不能为空，否则 Agent 永远无法调用工具，属于配置错误。"""
        tools = [item.strip() for item in value.split(",") if item.strip()]
        if not tools:
            raise ValueError("allowed_tools 不能为空")
        return ",".join(tools)

    @property
    def allowed_tool_set(self) -> frozenset[str]:
        """把逗号分隔的白名单解析成不可变集合，供安全策略使用。"""
        return frozenset(item.strip() for item in self.allowed_tools.split(",") if item.strip())

    def security_policy(self) -> SecurityPolicy:
        """把配置映射为不可变安全策略。

        统一在这里转换，保证 Agent / Server / 评测使用完全相同的限制值，
        避免「Agent 限 10 次、Server 限 20 次」这类配置漂移。
        """
        return SecurityPolicy(
            max_input_chars=self.max_input_chars,
            max_tool_output_chars=self.max_tool_output_chars,
            max_tool_calls=self.max_tool_calls,
            rate_limit_calls=self.tool_rate_limit_per_minute,
            rate_limit_window_seconds=60.0,
            allowed_tools=self.allowed_tool_set,
        )


def load_settings(
    *,
    env_file: str | Path | None = "auto",
    overrides: Mapping[str, Any] | None = None,
) -> Settings:
    """构建配置对象。

    :param env_file: ``"auto"`` 表示自动向上查找；``None`` 表示完全忽略 .env
    :param overrides: 最高优先级覆盖项（测试中常用）
    :raises pydantic.ValidationError: 配置缺失或不合法
    """
    resolved_env: str | None
    if env_file == "auto":
        found = find_env_file()
        resolved_env = str(found) if found is not None else None
    else:
        resolved_env = str(env_file) if env_file is not None else None

    values: dict[str, Any] = dict(overrides or {})
    # 测试模式：只要调用方没有显式传 Key，就注入占位值，保证 CI 无需任何 Secret。
    # 注意：这里会覆盖 .env 中的真实 Key，确保测试绝不会误发真实请求。
    if is_test_mode() and "deepseek_api_key" not in values:
        values["deepseek_api_key"] = TEST_API_KEY

    # pydantic-settings 在运行期支持 _env_file 参数，但类型存根未声明，需显式忽略
    return Settings(_env_file=resolved_env, **values)  # type: ignore[call-arg]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程级配置单例，避免重复解析 .env。"""
    return load_settings()


def reset_settings_cache() -> None:
    """清空配置缓存，测试切换环境变量后调用。"""
    get_settings.cache_clear()


__all__ = [
    "TEST_API_KEY",
    "Settings",
    "find_env_file",
    "get_settings",
    "is_test_mode",
    "load_settings",
    "reset_settings_cache",
]
