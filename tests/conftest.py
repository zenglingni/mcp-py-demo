"""测试全局 fixtures。

三条隔离原则：
1. 每个用例前重置指标与配置缓存，避免跨用例污染；
2. 默认关闭日志输出，需要断言日志的用例自行接管 stream；
3. Settings 使用显式参数，不读取开发者本地 .env，保证 CI/本地结果一致。
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

# 支持未安装为包时直接运行 pytest
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mcp_demo.config import TEST_API_KEY, Settings, reset_settings_cache  # noqa: E402
from mcp_demo.logging_setup import configure_logging  # noqa: E402
from mcp_demo.security import SecurityPolicy  # noqa: E402
from mcp_demo.telemetry import reset_metrics  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_state() -> Iterator[None]:
    """用例级隔离：指标 + 配置缓存 + 日志级别。"""
    configure_logging(level="CRITICAL", force=True)
    reset_metrics()
    reset_settings_cache()
    yield
    reset_metrics()
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    """离线测试配置：占位 Key，绝不发真实请求。"""
    return Settings(
        _env_file=None,
        deepseek_api_key=TEST_API_KEY,
        deepseek_base_url="https://api.deepseek.com",
        deepseek_model="deepseek-chat",
        mcp_streamable_url="http://127.0.0.1:8002/mcp",
        max_agent_steps=4,
        tool_timeout_seconds=1.0,
        trace_file="",
    )


@pytest.fixture
def policy() -> SecurityPolicy:
    """默认安全策略（与线上默认值一致）。"""
    return SecurityPolicy()


@pytest.fixture
def project_root() -> Path:
    return ROOT
