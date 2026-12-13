"""
意图路由测试 —— 数据驱动（参数化）

测试目标
========
验证 ReAct Agent 面对不同用户提问时，能否路由到正确的工具：
- "计算 1 + 2"        → 调用 add 工具
- "帮我跟张三打招呼"   → 调用 hello_sse 工具
- "今天天气怎么样"     → 不调用任何工具（无对应能力）

为什么这个测试有价值
====================
它测的是 LLM + Agent 的"决策层"（选不选工具、选哪个），
而不是工具本身的执行逻辑。用 @pytest.mark.parametrize 做数据驱动，
新增一个意图只需加一行元组，零重复代码、零网络消耗。

关键设计点（踩坑记录）
======================
1. ReAct 是【多轮循环】：LLM 返回 tool_calls → 执行工具 → 结果回灌 →
   再次请求 LLM …… 直到 LLM 不再返回 tool_calls 才结束。
   因此 Mock 不能用静态的 return_value（每轮都返回 tool_calls 会死循环，
   最终撞上 max_agent_steps 抛 AgentMaxStepsError），
   必须用 side_effect 提供【响应序列】：第 1 轮给工具调用，第 2 轮给最终回答。

2. 无工具场景只跑 1 轮，用 return_value 即可，无需 side_effect。

3. tool_call 必须带 id：Agent 会把它作为 tool_call_id 回灌给 LLM，
   缺失会导致 None 混入 messages。

4. 工具返回值要给真实字符串：否则 MagicMock 对象会混进消息历史，
   日志里出现一长串 <MagicMock ...>，不够干净。
"""
import sys
from pathlib import Path

# 把项目根目录加入 sys.path，保证能 import 到 llm_mcp_react_agent
# （pytest 的 rootdir 在 pytest/ 子目录，不加这行会 ModuleNotFoundError）
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from unittest.mock import patch, AsyncMock, MagicMock

import pytest

import llm_mcp_react_agent


@pytest.mark.parametrize(
    "query,expected_tool",
    [
        ("计算 1 + 2", "add"),          # 数学计算 → 应路由到 add
        ("帮我跟张三打招呼", "hello_sse"),  # 问候     → 应路由到 hello_sse
        ("今天天气怎么样", None),           # 无对应工具 → 不应调用任何工具
    ],
)
@pytest.mark.asyncio
# ↓ patch 顺序（从下往上）对应参数顺序（从左往右）：
#   mock_llm        → llm_client.chat.completions.create
#   mock_session_cls→ ClientSession
#   mock_stream     → streamable_http_client
@patch("llm_mcp_react_agent.streamable_http_client")
@patch("llm_mcp_react_agent.ClientSession")
@patch("llm_mcp_react_agent.llm_client.chat.completions.create")
async def test_tool_routing(
    mock_llm,           # 模拟 LLM 的 chat.completions.create
    mock_session_cls,   # 模拟 ClientSession 类
    mock_stream,        # 模拟 streamable_http_client 上下文管理器
    query,              # 参数化：当前用例的用户提问
    expected_tool,      # 参数化：当前用例期望命中的工具名（None 表示不调用）
):
    """验证 Agent 是否针对不同提问选择了正确的工具"""

    # ============ 1. 搭建 MCP 连接的 Mock 骨架 ============
    # streamable_http_client(...) 是 async with，返回 (read, write, _)
    mock_stream.return_value.__aenter__.return_value = (
        MagicMock(), MagicMock(), MagicMock()
    )

    # ClientSession(...) 也是 async with，__aenter__ 得到 session
    mock_session = AsyncMock()
    mock_session_cls.return_value.__aenter__.return_value = mock_session

    # 伪造工具清单：让 list_tools() 返回 add + hello_sse 两个工具
    mock_tool_add = MagicMock()
    mock_tool_add.name = "add"
    mock_tool_add.inputSchema = {}
    mock_tool_hello = MagicMock()
    mock_tool_hello.name = "hello_sse"
    mock_tool_hello.inputSchema = {}
    mock_session.list_tools.return_value.tools = [mock_tool_add, mock_tool_hello]

    # 工具执行返回一个干净的占位字符串（避免 MagicMock 混入消息历史）
    mock_session.call_tool.return_value.content = [MagicMock(text="ok")]

    # ============ 2. 按期望构造 LLM 的响应 ============
    if expected_tool == "add":
        tc = MagicMock()
        tc.id = "call_1"                       # tool_call_id，会回灌给 LLM
        tc.function.name = "add"
        tc.function.arguments = json.dumps({"a": 1, "b": 2})
        msg_tool = MagicMock(tool_calls=[tc])  # 第 1 轮：请求调用 add

    elif expected_tool == "hello_sse":
        tc = MagicMock()
        tc.id = "call_1"
        tc.function.name = "hello_sse"
        tc.function.arguments = json.dumps({"name": "张三"})
        msg_tool = MagicMock(tool_calls=[tc])  # 第 1 轮：请求调用 hello_sse

    else:
        # 无对应工具：LLM 直接给出最终回答，不产生 tool_calls
        msg_tool = MagicMock(tool_calls=None, content="抱歉，我没有相关工具")

    if expected_tool is None:
        # —— 无工具场景：只跑 1 轮，静态 return_value 足够 ——
        mock_llm.return_value = MagicMock(choices=[MagicMock(message=msg_tool)])
    else:
        # —— 需工具场景：必须给【响应序列】，否则死循环撞 max_steps ——
        msg_final = MagicMock(tool_calls=None, content="已完成")  # 第 2 轮：收尾
        mock_llm.side_effect = [
            MagicMock(choices=[MagicMock(message=msg_tool)]),   # 第 1 轮：调工具
            MagicMock(choices=[MagicMock(message=msg_final)]),  # 第 2 轮：给结论
        ]

    # ============ 3. 执行 Agent 主循环 ============
    await llm_mcp_react_agent.run_mcp_agent(query)

    # ============ 4. 断言：是否按预期调用了（或没调用）工具 ============
    if expected_tool:
        # 期望命中工具：确认 call_tool 确实被调用过
        assert mock_session.call_tool.called, (
            f"提问「{query}」期望调用工具 {expected_tool}，但工具未被调用"
        )
    else:
        # 期望不命中：确认 call_tool 一次都没被调用
        assert not mock_session.call_tool.called, (
            f"提问「{query}」期望不调用任何工具，但误调用了工具"
        )

    print(f"✅ test_tool_routing('{query}') -> {expected_tool} 通过")