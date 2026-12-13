"""
MCP Server — Streamable HTTP 服务端

基于官方 FastMCP 构建，暴露两个工具：
- hello_sse: 向指定的人发送问候
- add: 两个数字相加

启动: python mcp_sse_server.py
"""
import uvicorn
from mcp.server.fastmcp import FastMCP

from logger import logger

# ============ 创建 FastMCP 实例 ============
mcp_server = FastMCP(
    name="demo-mcp-server",
    version="1.0.0",
    description="MCP Demo Server with hello & add tools",
)


# ============ 工具定义 ============
@mcp_server.tool()
async def hello_sse(name: str) -> str:
    """
    向指定的人发送问候

    Args:
        name: 人名（非空字符串）
    """
    if not name or not name.strip():
        raise ValueError("name 不能为空")
    logger.info(f"hello_sse called, name={name}")
    return f"✅ Hello {name.strip()}, MCP Streamable-HTTP 调用成功!"


@mcp_server.tool()
async def add(a: int, b: int) -> int:
    """
    两个数字相加

    Args:
        a: 第一个整数
        b: 第二个整数
    """
    logger.info(f"add called, a={a}, b={b}")
    result = a + b
    logger.info(f"add result={result}")
    return result


# ============ 启动入口 ============
if __name__ == "__main__":
    logger.info("启动 MCP Server on http://127.0.0.1:8002")
    app = mcp_server.streamable_http_app()
    uvicorn.run(app, host="127.0.0.1", port=8002, log_level="info")
