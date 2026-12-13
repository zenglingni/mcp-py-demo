"""
MCP Server 黑盒协议测试

直接用 httpx 发 JSON-RPC 请求，验证 initialize 握手
⚠️ 运行前需要先启动 server: python mcp_sse_server.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pytest
import httpx

MCP_URL = "http://127.0.0.1:8002/mcp"


@pytest.mark.asyncio
async def test_initialize():
    """测试 MCP initialize 握手"""
    async with httpx.AsyncClient() as client:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "pytest-blackbox", "version": "1.0"}
            }
        }
        resp = await client.post(
            MCP_URL,
            json=payload,
            headers={"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        )
        assert resp.status_code == 200
        print(f"✅ initialize 响应: {resp.text[:300]}")
