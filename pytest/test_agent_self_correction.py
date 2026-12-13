"""
Agent 自我纠错测试

场景：LLM 传错参数 → 工具报错 → 错误信息反哺 → LLM 修正 → 成功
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
async def test_self_correction(mock_llm, mock_session_cls, mock_stream):
    """参数错误 → 报错 → 修正 → 成功"""
    # Mock MCP
    mock_stream.return_value.__aenter__.return_value = (MagicMock(), MagicMock(), MagicMock())
    mock_session = AsyncMock()
    mock_session_cls.return_value.__aenter__.return_value = mock_session

    mock_tool = MagicMock()
    mock_tool.name = "add"
    mock_tool.inputSchema = {"type": "object"}
    mock_session.list_tools.return_value.tools = [mock_tool]

    # 第1次抛异常，第2次成功
    mock_call_result = MagicMock()
    mock_call_result.content = [MagicMock(text="579")]
    mock_session.call_tool.side_effect = [
        Exception("Validation Error: a is not an integer"),
        mock_call_result,
    ]

    # Mock LLM 三次回复
    tc_bad = MagicMock()
    tc_bad.id = "call_bad"
    tc_bad.function.name = "add"
    tc_bad.function.arguments = json.dumps({"a": "abc", "b": 456})
    msg1 = MagicMock(tool_calls=[tc_bad])

    tc_good = MagicMock()
    tc_good.id = "call_good"
    tc_good.function.name = "add"
    tc_good.function.arguments = json.dumps({"a": 123, "b": 456})
    msg2 = MagicMock(tool_calls=[tc_good])

    msg3 = MagicMock(tool_calls=None, content="123 + 456 = 579")

    mock_llm.side_effect = [
        MagicMock(choices=[MagicMock(message=msg1)]),
        MagicMock(choices=[MagicMock(message=msg2)]),
        MagicMock(choices=[MagicMock(message=msg3)]),
    ]

    # 执行
    result = await llm_mcp_react_agent.run_mcp_agent("计算 123 + 456")

    # 断言
    assert "579" in result
    assert mock_llm.call_count == 3
    assert mock_session.call_tool.call_count == 2

    # 验证错误信息反哺
    second_call_messages = mock_llm.call_args_list[1][1]["messages"]
    error_msg = next(
        (m["content"] for m in second_call_messages if m.get("role") == "tool"),
        None
    )
    assert error_msg is not None
    assert "Validation Error" in error_msg
    print("✅ test_self_correction 通过")
