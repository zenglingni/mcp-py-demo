"""
自定义异常体系

分层设计，方便上层统一 catch 和记录日志。
"""


class MCPDemoError(Exception):
    """所有自定义异常的基类"""
    pass


class MCPConnectionError(MCPDemoError):
    """MCP 连接失败"""
    pass


class ToolExecutionError(MCPDemoError):
    """工具执行失败"""

    def __init__(self, tool_name: str, args: dict, msg: str):
        super().__init__(f"[{tool_name}] 执行失败: {msg}, 参数={args}")
        self.tool_name = tool_name
        self.args = args


class AgentMaxStepsError(MCPDemoError):
    """Agent 超过最大循环步数"""
    pass
