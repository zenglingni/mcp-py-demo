"""MCP Server 启动入口（兼容旧命令）。

用法::

    python mcp_sse_server.py

真正的实现在 ``src/mcp_demo/server.py``，这里只做路径引导，
保证「从项目根目录直接运行」与「安装为包后运行」行为一致。
"""

import sys
from pathlib import Path

# 未安装为包时，把 src 加入导入路径；已安装时该操作无副作用
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from mcp_demo.server import main  # noqa: E402 - 必须在 sys.path 注入之后导入

if __name__ == "__main__":
    main()
