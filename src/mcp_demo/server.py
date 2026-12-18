"""MCP Server 适配层。

职责边界：
- 只做「协议适配」：把 FastMCP 的调用转成 :func:`tools.invoke_tool`；
- 不写业务逻辑：工具语义在 ``tools.py``，安全检查在 ``security.py``；
- 每次工具调用生成独立 Trace，并输出指标，便于观测线上真实调用。

异常策略：
工具执行失败时抛出领域异常，由 FastMCP 转换为 ``isError`` 响应。
这样协议连接不会断，模型能拿到错误文本自我纠错，而不是整条会话崩溃。
"""

# 注意：本模块刻意不使用 `from __future__ import annotations`。
# FastMCP 1.x 在注册工具时会直接对参数注解做 `issubclass` 判断，
# 字符串化的注解会触发 `TypeError: issubclass() arg 1 must be a class`。
from typing import Any

import uvicorn
from mcp.server.fastmcp import FastMCP

from .config import Settings, get_settings
from .contracts import load_contract_bundle
from .exceptions import SecurityViolationError
from .logging_setup import get_logger
from .security import SecurityPolicy, emit_security_alert
from .telemetry import get_metrics, span, trace_scope
from .tools import invoke_tool

logger = get_logger(__name__)

SERVER_NAME = "demo-mcp-server"
SERVER_VERSION = "2.0.0"


def _execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    policy: SecurityPolicy,
) -> Any:
    """在独立 Trace 中执行一次工具调用。

    Server 端不共享 Agent 的 trace：MCP 是跨进程边界，服务端需要自己的链路，
    通过工具名/时间关联即可；强行透传 trace_id 需要扩展 MCP metadata，Demo 阶段不引入。
    """
    with trace_scope() as recorder:
        with span(recorder, "server.tool", tool=tool_name):
            try:
                outcome = invoke_tool(tool_name, arguments, policy=policy, recorder=recorder)
            except SecurityViolationError as exc:
                # 安全拦截属于高危事件，必须同时写告警与指标；异常继续抛出给 MCP 转 isError
                emit_security_alert(exc.code, detail=exc.detail, recorder=recorder)
                get_metrics().incr("mcp_server_tool_calls_total", tool=tool_name, status="blocked")
                raise
            except Exception:
                get_metrics().incr("mcp_server_tool_calls_total", tool=tool_name, status="error")
                raise
            get_metrics().incr("mcp_server_tool_calls_total", tool=tool_name, status="ok")
            return outcome.value


def create_server(
    settings: Settings | None = None,
    *,
    policy: SecurityPolicy | None = None,
) -> FastMCP:
    """构建 MCP Server。

    :param settings: 配置对象，默认读取单例
    :param policy: 安全策略，默认由配置映射
    """
    resolved_settings = settings or get_settings()
    resolved_policy = policy or resolved_settings.security_policy()
    bundle = load_contract_bundle()

    server = FastMCP(
        name=SERVER_NAME,
        version=SERVER_VERSION,
        description="MCP Demo Server：提供 hello_sse 与 add 两个可评测工具",
    )
    # FastMCP 1.x 不会把 version 透传给低层 Server，initialize 响应会退回 SDK 版本号。
    # 这里显式同步，保证「契约文件 / serverInfo / README」三处版本一致。
    server._mcp_server.version = SERVER_VERSION  # noqa: SLF001 - 公开 API 尚未覆盖该字段

    # 工具描述直接来自契约文件，避免「代码里写一份、文档里写一份」造成语义漂移
    hello_contract = bundle.tool("hello_sse")
    add_contract = bundle.tool("add")

    @server.tool(name="hello_sse", description=hello_contract.description)
    async def hello_sse(name: str) -> str:
        """向指定的人发送问候（参数由 FastMCP 按类型提示自动生成 Schema）。"""
        return _execute_tool("hello_sse", {"name": name}, resolved_policy)

    @server.tool(name="add", description=add_contract.description)
    async def add(a: int, b: int) -> int:
        """计算两个整数的和。"""
        return _execute_tool("add", {"a": a, "b": b}, resolved_policy)

    return server


def server_metadata() -> dict[str, Any]:
    """返回服务端元数据，供健康检查、协议测试与文档生成复用。"""
    bundle = load_contract_bundle()
    return {
        "name": SERVER_NAME,
        "version": SERVER_VERSION,
        "protocol_version": bundle.protocol_version,
        "tools": sorted(bundle.tool_names),
    }


def main() -> None:
    """以 Streamable-HTTP 方式启动服务。

    绑定地址来自配置，默认仅监听 ``127.0.0.1``，
    避免开发机上的 Demo Server 意外暴露到局域网。
    """
    settings = get_settings()
    server = create_server(settings)
    app = server.streamable_http_app()
    logger.info(
        "启动 MCP Server",
        extra={"event": "server.start", "status": "starting", "code": f"{settings.mcp_server_host}:{settings.mcp_server_port}"},
    )
    # uvicorn.run 会阻塞事件循环，这是进程入口的正常行为；测试通过 monkeypatch 覆盖
    uvicorn.run(app, host=settings.mcp_server_host, port=settings.mcp_server_port, log_level="info")  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover - 进程入口
    main()


__all__ = ["SERVER_NAME", "SERVER_VERSION", "create_server", "main", "server_metadata"]
