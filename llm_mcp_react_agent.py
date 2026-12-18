"""ReAct Agent 启动入口（兼容旧命令）。

用法::

    python llm_mcp_react_agent.py

需要先启动 MCP Server（默认 http://127.0.0.1:8002/mcp）并配置 .env。
核心实现在 ``src/mcp_demo/agent.py``。
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mcp_demo.agent import run_mcp_agent  # noqa: E402 - 必须在 sys.path 注入之后导入

if __name__ == "__main__":
    asyncio.run(run_mcp_agent())
