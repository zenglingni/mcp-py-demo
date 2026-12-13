"""
Agent 正常流程测试
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import json
from unittest.mock import patch, AsyncMock, MagicMock

import llm_mcp_react_agent

@pytest.mark.asyncio
@patch("llm_mcp_react_agent.streamable_http_client")
@patch("llm_mcp_react_agent.ClientSession")
@patch("llm_mcp_react_agent.llm_client.chat.completions.create")
async def test_agent_normal_flow(mock_llm, mock_session_cls, mock_stream):
    """正常流程：调用 add(123,456) → 返回 579 → 总结"""
    # Mock MCP 连接
    mock_stream.return_value.__aenter__.return_value = (MagicMock(), MagicMock(), MagicMock())
    mock_session = AsyncMock()
    mock_session_cls.return_value.__aenter__.return_value = mock_session

    # 伪造工具列表
    mock_tool = MagicMock()
    mock_tool.name = "add"
    mock_tool.inputSchema = {"type": "object"}
    mock_session.list_tools.return_value.tools = [mock_tool]

    # 伪造工具返回
    mock_call_result = MagicMock()
    mock_call_result.content = [MagicMock(text="579")]
    mock_session.call_tool = AsyncMock(return_value=mock_call_result)

    # Mock LLM 回复
    tc = MagicMock()
    tc.id = "call_1"
    tc.function.name = "add"
    tc.function.arguments = json.dumps({"a": 123, "b": 456})
    msg1 = MagicMock(tool_calls=[tc])
    msg2 = MagicMock(tool_calls=None, content="123 + 456 = 579")

    mock_llm.side_effect = [
        MagicMock(choices=[MagicMock(message=msg1)]),
        MagicMock(choices=[MagicMock(message=msg2)]),
    ]

    # 执行
    result = await llm_mcp_react_agent.run_mcp_agent("计算 123 + 456")

    # 断言
    assert "579" in result
    assert mock_llm.call_count == 2
    mock_session.call_tool.assert_called_once_with("add", {"a": 123, "b": 456})
    print("✅ test_agent_normal_flow 通过")
