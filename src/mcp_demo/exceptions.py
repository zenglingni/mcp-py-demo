"""分层异常体系。

设计原则：
1. 所有自定义异常继承 :class:`MCPDemoError`，上层可以用一个 ``except`` 兜底；
2. 需要被评测/门禁识别的异常都携带稳定的 ``code`` 字段，避免下游靠字符串匹配；
3. 异常文本只描述语义，不携带密钥等敏感信息（脱敏在 ``redaction`` 层完成）。
"""

from __future__ import annotations

from typing import Any


class MCPDemoError(Exception):
    """项目内所有自定义异常的基类。"""


class ConfigurationError(MCPDemoError):
    """配置缺失或不合法（如未配置 API Key、URL 协议不安全）。"""


class MCPConnectionError(MCPDemoError):
    """MCP 传输层连接 / 握手失败。"""


class ToolExecutionError(MCPDemoError):
    """工具实现内部执行失败。

    :param tool_name: 出错的工具名
    :param arguments: 调用参数（用于复盘，写入日志/追踪前会脱敏）
    :param message: 人类可读错误原因
    :param code: 稳定的机器可读错误码，评测层据此断言
    """

    def __init__(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        message: str,
        *,
        code: str = "TOOL_EXECUTION_FAILED",
    ) -> None:
        super().__init__(f"[{tool_name}] 执行失败: {message}, 参数={arguments}")
        self.tool_name = tool_name
        self.arguments = arguments
        self.code = code


class ToolNotFoundError(ToolExecutionError):
    """请求了未注册的工具。"""

    def __init__(self, tool_name: str, arguments: dict[str, Any]) -> None:
        super().__init__(tool_name, arguments, "工具未注册", code="TOOL_NOT_FOUND")


class ProtocolError(MCPDemoError):
    """MCP / JSON-RPC 协议契约被破坏。

    典型场景：工具参数不是合法 JSON 对象、JSON-RPC 报文缺少 result/error、
    实际工具 Schema 与版本化契约不一致。
    """

    def __init__(self, message: str, *, code: str = "PROTOCOL_ERROR") -> None:
        super().__init__(message)
        self.code = code


class SecurityViolationError(MCPDemoError):
    """安全防线拦截。

    ``code`` 取值示例：``PROMPT_INJECTION``、``TOOL_NOT_ALLOWED``、
    ``TOOL_BUDGET_EXCEEDED``、``UNSAFE_ENDPOINT``。
    """

    def __init__(self, code: str, message: str, *, detail: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.detail = detail or {}


class AgentMaxStepsError(MCPDemoError):
    """Agent 超过最大循环步数，主动熔断防止死循环耗尽资源。

    ``partial_result`` 保存熔断前的步骤与工具调用记录，
    这样评测层仍能对「已发生的副作用」做归因，而不是只看到一条异常。
    """

    def __init__(self, max_steps: int, *, partial_result: Any | None = None) -> None:
        super().__init__(f"Agent 超过最大循环步数: {max_steps}")
        self.max_steps = max_steps
        self.partial_result = partial_result


class ModelResponseError(MCPDemoError):
    """模型返回结构异常（空 choices、空 message 等）。

    把「基础设施故障」与「模型行为不符合预期」区分开，
    评测层可以据此判断失败责任方。
    """

    def __init__(self, message: str, *, code: str = "MODEL_RESPONSE_INVALID") -> None:
        super().__init__(message)
        self.code = code
