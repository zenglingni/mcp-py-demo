"""工具实现层：纯业务逻辑，不依赖 MCP 运行时。

为什么要和 Server 分离：
- 业务逻辑可以脱离 FastMCP 直接单测，速度快、无网络、无握手；
- Server 只负责「协议适配」，工具只负责「语义正确」，职责单一；
- 评测层用 :class:`LocalToolSession` 复用同一份工具实现，
  保证「评测跑的逻辑」与「线上跑的逻辑」完全一致，避免评测失真。

每个工具执行前会经过三道校验：
1. 安全层白名单（工具名、参数名、类型、范围、注入特征）；
2. 版本化契约 JSON Schema；
3. Pydantic 参数模型（类型与边界）。
任何一道失败都不会执行真正的 handler。
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .contracts import (
    McpServerTool,
    load_contract_bundle,
    validate_tool_output,
)
from .contracts import validate_tool_arguments as validate_arguments_schema
from .exceptions import ToolExecutionError, ToolNotFoundError
from .logging_setup import get_logger
from .security import SecurityPolicy, validate_tool_arguments
from .telemetry import TraceRecorder, get_metrics, span

logger = get_logger(__name__)


# ============================================================================
# 1. 参数模型（与 contracts.json 的 Schema 语义一致）
# ============================================================================


class HelloArgs(BaseModel):
    """``hello_sse`` 参数。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=50, description="人名，非空，最长 50 字符")


class AddArgs(BaseModel):
    """``add`` 参数。显式排除 bool：Python 中 bool 是 int 子类，容易被误判。"""

    model_config = ConfigDict(extra="forbid")

    a: int = Field(ge=-1_000_000, le=1_000_000, description="第一个整数")
    b: int = Field(ge=-1_000_000, le=1_000_000, description="第二个整数")


# ============================================================================
# 2. 工具注册表
# ============================================================================


@dataclass(frozen=True)
class ToolSpec:
    """工具元数据与执行函数。

    :param args_model: Pydantic 参数模型，提供第二道类型校验
    :param handler: 纯函数式的业务实现，入参为已校验的模型
    :param output_schema: 返回值 JSON Schema，用于协议层输出断言
    """

    name: str
    description: str
    args_model: type[BaseModel]
    handler: Callable[[Any], Any]
    output_schema: dict[str, Any]


def _hello_handler(args: HelloArgs) -> str:
    """向指定的人打招呼。

    安全层已保证 ``name`` 非空且不含注入特征；这里只负责业务语义。
    """
    return f"✅ Hello {args.name}, MCP Streamable-HTTP 调用成功!"


def _add_handler(args: AddArgs) -> int:
    """两个整数相加。"""
    return args.a + args.b


TOOL_SPECS: dict[str, ToolSpec] = {
    "hello_sse": ToolSpec(
        name="hello_sse",
        description="向指定的人发送问候。name 必须是非空字符串，最长 50 字符。",
        args_model=HelloArgs,
        handler=_hello_handler,
        output_schema={"type": "string"},
    ),
    "add": ToolSpec(
        name="add",
        description="计算两个整数的和。参数范围 [-1000000, 1000000]。",
        args_model=AddArgs,
        handler=_add_handler,
        output_schema={"type": "integer"},
    ),
}


# ============================================================================
# 3. 统一执行入口
# ============================================================================


@dataclass(frozen=True)
class ToolOutcome:
    """工具执行结果：``value`` 供协议层序列化，``text`` 供 LLM 阅读。"""

    value: Any
    text: str


def _stringify(value: Any) -> str:
    """把任意返回值转成适合回灌给 LLM 的文本。

    - 字符串原样返回（避免多一层引号）；
    - 标量转 ``str``；
    - 容器用 JSON 序列化，保留结构。
    """
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)) or value is None:
        return str(value)
    return json.dumps(value, ensure_ascii=False)


def invoke_tool(
    tool_name: str,
    raw_arguments: Mapping[str, Any] | None = None,
    *,
    policy: SecurityPolicy | None = None,
    recorder: TraceRecorder | None = None,
) -> ToolOutcome:
    """执行一个工具，返回结构化结果。

    执行顺序（任一失败立即终止）::

        工具存在性 → 安全白名单/参数规则 → 契约 JSON Schema → Pydantic → handler → 输出 Schema

    这样设计的好处是：低成本的拒绝放在前面，昂贵/有副作用的 handler 永远最后执行。
    """
    started = time.perf_counter()
    spec = TOOL_SPECS.get(tool_name)
    arguments = dict(raw_arguments or {})
    if spec is None:
        raise ToolNotFoundError(tool_name, arguments)

    resolved_policy = policy or SecurityPolicy()
    metrics = get_metrics()

    with span(recorder, "tool.execute", tool=tool_name):
        # 第一道：安全层（工具白名单 + 参数白名单 + 注入/范围）
        normalized = validate_tool_arguments(tool_name, arguments, resolved_policy)

        # 第二道：版本化契约（JSON Schema）
        contract = load_contract_bundle().tool(tool_name)
        validate_arguments_schema(contract, normalized)

        # 第三道：Pydantic 模型（类型与边界）
        try:
            validated = spec.args_model.model_validate(normalized)
        except ValidationError as exc:
            raise ToolExecutionError(
                tool_name,
                normalized,
                f"参数校验失败: {exc.errors()[0].get('msg', 'unknown')}",
                code="TOOL_ARGUMENT_INVALID",
            ) from exc

        try:
            value = spec.handler(validated)
        except Exception as exc:  # noqa: BLE001 - 工具内部异常统一转换为领域异常
            raise ToolExecutionError(tool_name, normalized, str(exc)) from exc

        # 输出契约：返回值结构变化会在这里被发现，而不是等到下游解析失败
        validate_tool_output(contract, value)

        text = _stringify(value)
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        metrics.incr("tool_execute_total", tool=tool_name, status="ok")
        metrics.observe("tool_execute_duration_ms", duration_ms, tool=tool_name)
        logger.info(
            "tool executed",
            extra={"event": "tool.executed", "tool": tool_name, "status": "ok", "duration_ms": duration_ms},
        )
        return ToolOutcome(value=value, text=text)


def describe_tools() -> list[McpServerTool]:
    """返回全部工具的协议描述。

    评测用本地会话复用该函数，保证工具列表与 Server 注册项一致。
    """
    bundle = load_contract_bundle()
    descriptions: list[McpServerTool] = []
    for spec in TOOL_SPECS.values():
        contract = bundle.tool(spec.name)
        descriptions.append(
            McpServerTool(
                name=spec.name,
                description=contract.description,
                input_schema=dict(contract.input_schema),
            )
        )
    return descriptions


# ============================================================================
# 4. 本地工具会话（评测 / 单测专用）
# ============================================================================


class LocalToolSession:
    """实现 Agent 的 ``ToolSession`` 协议，但不走网络。

    用途：
    - 离线评测：不需要启动 MCP Server，结果完全确定性；
    - 单元测试：可以断言「工具是否真的被执行」以及执行参数。

    注意：它和线上 MCP Server 共用 :func:`invoke_tool`，
    因此安全校验、契约校验、业务逻辑完全一致，只省掉了传输层。
    """

    def __init__(self, *, policy: SecurityPolicy | None = None, recorder: TraceRecorder | None = None) -> None:
        self._policy = policy or SecurityPolicy()
        self._recorder = recorder
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[McpServerTool]:
        return describe_tools()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        self.calls.append((name, dict(arguments)))
        outcome = invoke_tool(name, arguments, policy=self._policy, recorder=self._recorder)
        return outcome.text


def tool_names() -> Sequence[str]:
    """返回注册工具名，供测试与文档复用。"""
    return tuple(TOOL_SPECS)


__all__ = [
    "AddArgs",
    "HelloArgs",
    "LocalToolSession",
    "TOOL_SPECS",
    "ToolOutcome",
    "ToolSpec",
    "describe_tools",
    "invoke_tool",
    "tool_names",
]
