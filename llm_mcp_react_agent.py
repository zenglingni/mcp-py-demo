"""
ReAct Agent 客户端

核心循环（ReAct 模式）：
1. 用户提问 → LLM 思考
2. LLM 返回 tool_calls → 执行 MCP 工具
3. 工具结果 → 反馈给 LLM → 回到步骤 2
4. LLM 不再调用工具 → 输出最终回答

特性：
- 并行工具调用
- 自我纠错（工具报错 → 错误信息反哺 → LLM 修正重试）
- 最大步数保护（防止死循环）
"""
import json
from typing import Any

from openai import OpenAI
from mcp import ClientSession

# ✅ 改这一行：streamablehttp_client（全小写）+ 别名
from mcp.client.streamable_http import streamablehttp_client as streamable_http_client

from config import settings
from exceptions import AgentMaxStepsError
from logger import logger, new_trace_id


# ============ LLM 客户端 ============
llm_client = OpenAI(
    api_key=settings.deepseek_api_key,
    base_url=settings.deepseek_base_url,
)


# ============ 工具 Schema 转换 ============
def _to_openai_tools(tools: list[Any]) -> list[dict]:
    """将 MCP 工具格式转换为 OpenAI function calling 格式"""
    openai_tools = []
    for tool in tools:
        # 兼容 inputSchema / input_schema 两种属性名
        schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", {})
        openai_tools.append({
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": schema,
            }
        })
    return openai_tools


# ============ Agent 主函数 ============
async def run_mcp_agent(user_query: str | None = None) -> str:
    """
    执行 ReAct Agent 主循环

    Args:
        user_query: 用户输入，为 None 时使用默认测试问题

    Returns:
        最终回答文本
    """
    tid = new_trace_id()
    query = user_query or "帮我跟王五打个招呼，再计算 123 + 456"
    logger.info(f"[trace_id={tid}] 用户提问: {query}")

    try:
        async with streamable_http_client(settings.mcp_streamable_url) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                logger.info("MCP 连接成功")

                # 获取工具列表
                tools_resp = await session.list_tools()
                openai_tools = _to_openai_tools(tools_resp.tools)
                logger.info(f"获取到 {len(openai_tools)} 个工具")

                # 初始化消息历史
                messages: list[dict] = [{"role": "user", "content": query}]

                # ============ ReAct 循环 ============
                for step in range(settings.max_agent_steps):
                    logger.info(f"[step={step+1}] 请求 LLM")

                    resp = llm_client.chat.completions.create(
                        model=settings.deepseek_model,
                        messages=messages,
                        tools=openai_tools,
                    )
                    llm_msg = resp.choices[0].message

                    # 没有工具调用 → 最终回答
                    if not llm_msg.tool_calls:
                        logger.info(f"[step={step+1}] 最终回答: {llm_msg.content}")
                        return llm_msg.content or ""

                    # 有工具调用 → 执行
                    logger.info(f"[step={step+1}] LLM 请求 {len(llm_msg.tool_calls)} 个工具")
                    messages.append(llm_msg.model_dump())

                    for tc in llm_msg.tool_calls:
                        fn_name = tc.function.name
                        fn_args = json.loads(tc.function.arguments)

                        try:
                            result = await session.call_tool(fn_name, fn_args)
                            result_text = result.content[0].text
                            logger.info(f"工具 {fn_name} 返回: {result_text}")
                        except Exception as e:
                            result_text = f"工具执行失败！错误: {e}。请修正参数后重试。"
                            logger.warning(f"工具 {fn_name} 失败: {e}")

                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": result_text,
                        })

                raise AgentMaxStepsError(settings.max_agent_steps)

    except AgentMaxStepsError:
        raise
    except Exception as e:
        logger.error(f"Agent 执行异常: {e}")
        raise


# ============ 入口 ============
if __name__ == "__main__":
    import asyncio
    asyncio.run(run_mcp_agent())
