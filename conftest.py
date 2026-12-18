"""根目录 conftest：把 ``src`` 加入导入路径。

作用：
- 本地直接 ``pytest`` 时无需先 ``pip install -e .``；
- 根目录入口脚本（mcp_sse_server.py / llm_mcp_react_agent.py）也依赖同样的路径布局；
- 统一在这里注入，避免每个测试文件重复写 ``sys.path.insert``。
"""

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
