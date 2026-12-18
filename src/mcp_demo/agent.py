"""ReAct Agent 核心。

职责：
1. 通过 MCP 拉取工具清单，转换成 OpenAI Function Calling 格式；
2. 驱动「LLM 思考 → 工具调用 → 结果回灌」循环；
3. 在每一步执行安全校验、资源限制、链路追踪与指标埋点；
4. 把工具错误转成自然语言反馈给模型，实现自我纠错；
5. 输出稳定的 :class:`AgentRunResult`，供语义断言与评测层消费。

可测试性设计：
- 模型与 MCP 会话都通过 Protocol 注入，单测/离线评测无需网络；
- 关闭循环、最大步数、超时等边界都有独立异常与 Trace 事件，便于归因。
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Protocol

from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from openai import AsyncOpenAI

from .config import Settings, get_settings
from .contracts import (
    AgentRunResult,
    AgentStepRecord,
    McpServerTool,
    ToolCallRecord,
    assert_schema_compatible,
    build_openai_tools,
    load_contract_bundle,
    parse_tool_arguments,
)
from .contracts import validate_tool_arguments as validate_tool_arguments_schema
from .exceptions import (
    AgentMaxStepsError,
    MCPConnectionError,
    MCPDemoError,
    ModelResponseError,
    ProtocolError,
    SecurityViolationError,
    ToolExecutionError,
)
from .logging_setup import get_logger
from .security import (
    RateLimiter,
    SecurityPolicy,
    ToolCallBudget,
    emit_security_alert,
    sanitize_tool_output,
    sanitize_user_input,
    validate_tool_arguments,
)
from .telemetry import TraceRecorder, get_metrics, span, trace_scope

logger = get_logger(__name__)

DEFAULT_QUERY = "帮我跟王五打个招呼，再计算 123 + 456"


# ============================================================================
# 1. 模型 / 会话抽象
# ============================================================================


@dataclass(frozen=True)
class ModelToolCall:
    """归一化后的模型工具调用。"""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ModelMessage:
    """归一化后的模型消息。

    只保留 ReAct 循环真正需要的字段，屏蔽 OpenAI SDK 的版本差异，
    让单测可以构造极小对象，不需要 Mock 整个 SDK。
    """

    content: str | None
    tool_calls: tuple[ModelToolCall, ...] = ()


class ChatModel(Protocol):
    """模型协议：任何实现该方法的对象都能驱动 Agent。"""

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelMessage:
        """请求一次模型补全。"""


class ToolSession(Protocol):
    """工具会话协议：真实 MCP 与本地评测共用。"""

    async def list_tools(self) -> list[McpServerTool]:
        """列出可用工具。"""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        """执行工具并返回文本结果。"""


class OpenAIChatModel:
    """OpenAI 兼容接口适配器（DeepSeek 复用同一协议）。

    为什么用 ``AsyncOpenAI``：
    ReAct 循环里同时存在 MCP 网络 IO 与模型 HTTP 请求，同步客户端会阻塞事件循环；
    使用异步客户端可以让两者共享同一个 loop，避免死锁。
    """

    def __init__(self, client: Any, model: str) -> None:
        self._client = client
        self._model = model

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAIChatModel:
        """按配置构建真实模型客户端。"""
        client = AsyncOpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
        return cls(client, settings.deepseek_model)

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelMessage:
        """请求模型并归一化响应。

        边界处理：
        - ``choices`` 为空：部分网关异常时会返回空数组，继续取 ``[0]`` 会 IndexError；
        - ``tool_calls`` 为空：正常最终回答；
        - ``arguments`` 为空：补 ``{}``，后续由协议层判定是否缺字段。
        """
        kwargs: dict[str, Any] = {"model": self._model, "messages": messages}
        if tools:
            kwargs["tools"] = tools
        response = await self._client.chat.completions.create(**kwargs)
        choices = getattr(response, "choices", None)
        if not choices:
            raise ModelResponseError("LLM 返回空 choices")
        message = choices[0].message
        tool_calls: list[ModelToolCall] = []
        for index, item in enumerate(getattr(message, "tool_calls", None) or []):
            function = getattr(item, "function", None)
            if function is None:
                continue
            tool_calls.append(
                ModelToolCall(
                    id=getattr(item, "id", None) or f"call_{index + 1}",
                    name=function.name,
                    arguments=function.arguments or "{}",
                )
            )
        content = getattr(message, "content", None)
        return ModelMessage(content=content, tool_calls=tuple(tool_calls))


class ScriptedChatModel:
    """按脚本回放的假模型。

    用途：
    - 单元测试：精确控制「第几轮返回什么」，覆盖自我纠错、死循环等分支；
    - 离线评测：回放固定脚本，保证同一用例每次运行结果完全一致（可复现）。
    """

    def __init__(self, responses: Sequence[ModelMessage | Mapping[str, Any]]) -> None:
        self._responses: list[ModelMessage] = [
            item if isinstance(item, ModelMessage) else message_from_mapping(item) for item in responses
        ]
        self.calls: list[dict[str, int]] = []

    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> ModelMessage:
        self.calls.append({"messages": len(messages), "tools": len(tools)})
        if not self._responses:
            raise ModelResponseError("脚本响应已耗尽")
        return self._responses.pop(0)

    @property
    def remaining(self) -> int:
        """剩余脚本条数，测试可断言没有多余响应。"""
        return len(self._responses)


def message_from_mapping(data: Mapping[str, Any], *, call_prefix: str = "call") -> ModelMessage:
    """把 JSON/字典脚本转换成 :class:`ModelMessage`。

    评测 fixtures 使用该函数，避免在 JSON 里重复写 OpenAI SDK 的完整结构。
    """
    raw_content = data.get("content")
    content = raw_content if isinstance(raw_content, str) or raw_content is None else str(raw_content)
    calls: list[ModelToolCall] = []
    raw_calls = data.get("tool_calls") or []
    if not isinstance(raw_calls, Sequence):
        raise ProtocolError("脚本 tool_calls 必须是数组", code="SCRIPT_INVALID")
    for index, item in enumerate(raw_calls):
        if not isinstance(item, Mapping):
            raise ProtocolError("脚本 tool_calls 元素必须是对象", code="SCRIPT_INVALID")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ProtocolError("脚本工具调用缺少 name", code="SCRIPT_INVALID")
        raw_arguments = item.get("arguments", {})
        arguments = raw_arguments if isinstance(raw_arguments, str) else json.dumps(raw_arguments, ensure_ascii=False)
        calls.append(
            ModelToolCall(
                id=str(item.get("id") or f"{call_prefix}_{index + 1}"),
                name=name,
                arguments=arguments,
            )
        )
    return ModelMessage(content=content, tool_calls=tuple(calls))


# ============================================================================
# 2. MCP 适配器
# ============================================================================


class MCPToolSession:
    """真实 MCP 会话适配器。"""

    def __init__(self, session: ClientSession) -> None:
        self._session = session

    async def list_tools(self) -> list[McpServerTool]:
        response = await self._session.list_tools()
        return [
            McpServerTool(
                name=tool.name,
                description=tool.description or "",
                input_schema=dict(getattr(tool, "inputSchema", {}) or {}),
            )
            for tool in response.tools
        ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = await self._session.call_tool(name, arguments)
        texts = [
            getattr(block, "text", "")
            for block in result.content
            if getattr(block, "type", "") == "text"
        ]
        text = "\n".join(item for item in texts if item)
        if result.isError:
            # 服务端把业务异常转成 isError 文本，这里还原成领域异常，便于统一处理
            raise ToolExecutionError(name, arguments, text or "MCP 工具返回错误", code="TOOL_REMOTE_ERROR")
        return text


@asynccontextmanager
async def open_mcp_session(url: str) -> AsyncIterator[MCPToolSession]:
    """建立 MCP Streamable-HTTP 会话。

    连接/握手失败统一转换为 :class:`MCPConnectionError`；
    会话内部抛出的领域异常（工具报错等）原样向上抛，避免被误判为连接故障。
    """
    async with AsyncExitStack() as stack:
        try:
            streams = await stack.enter_async_context(streamablehttp_client(url))
        except Exception as exc:  # noqa: BLE001 - 传输层异常统一包装
            raise MCPConnectionError(f"MCP 连接失败: {type(exc).__name__}") from exc
        read, write, _ = streams
        try:
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
        except MCPDemoError:
            raise
        except Exception as exc:  # noqa: BLE001 - 握手异常统一包装
            raise MCPConnectionError(f"MCP 握手失败: {type(exc).__name__}") from exc
        yield MCPToolSession(session)


# ============================================================================
# 3. ReAct 主循环
# ============================================================================


def _assistant_message(message: ModelMessage) -> dict[str, Any]:
    """把归一化消息还原成 OpenAI 历史消息格式。

    ReAct 循环必须把模型的 ``tool_calls`` 原样写回历史，
    否则下一轮模型无法把 ``role=tool`` 结果与调用对应起来。
    """
    return {
        "role": "assistant",
        "content": message.content or "",
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ],
    }


async def _execute_tool_call(
    *,
    tool_call: ModelToolCall,
    step: int,
    index: int,
    session: ToolSession,
    advertised: frozenset[str],
    policy: SecurityPolicy,
    budget: ToolCallBudget,
    limiter: RateLimiter,
    timeout_seconds: float,
    recorder: TraceRecorder,
) -> ToolCallRecord:
    """执行一次工具调用，并把所有失败降级成可反馈给模型的文本。

    关键设计：**工具失败不抛给主循环**（安全/协议/执行异常都在这里被捕获），
    这样 Agent 可以继续下一轮自我纠错；只有「模型不可用」「超过最大步数」
    这类无法自愈的问题才会终止整个运行。
    """
    started = time.perf_counter()
    name = tool_call.name
    arguments: dict[str, Any] = {}
    result_text = ""
    error_code: str | None = None
    ok = False

    # 显式事件 + span 双写：
    # - 事件便于按 event 名做门禁断言；
    # - span 便于还原调用树与耗时。
    recorder.add("tool.call", tool=name, step=step)
    with span(recorder, "tool.call", tool=name, step=step):
        try:
            # 1) 幻觉工具拦截：即使白名单允许，只要服务端没暴露也不允许调用
            if name not in advertised:
                raise SecurityViolationError(
                    "TOOL_NOT_AVAILABLE",
                    f"工具 {name} 未被服务端暴露",
                    detail={"tool": name},
                )

            # 2) 解析参数 + 安全白名单 + 契约 Schema
            arguments = parse_tool_arguments(tool_call.arguments)
            validate_tool_arguments(name, arguments, policy)
            validate_tool_arguments_schema(load_contract_bundle().tool(name), arguments)

            # 3) 资源限制：预算 → 限流 → 超时
            budget.consume(name)
            limiter.check("agent_tool_call")

            output = await asyncio.wait_for(session.call_tool(name, arguments), timeout=timeout_seconds)
            result_text = sanitize_tool_output(output, policy.max_tool_output_chars)
            ok = True
            recorder.add("tool.result", tool=name, ok=True, preview=result_text[:200])
            get_metrics().incr("agent_tool_results_total", tool=name, status="ok")
        except SecurityViolationError as exc:
            error_code = exc.code
            result_text = f"安全策略拦截：{exc.code}。该工具调用已阻止。"
            emit_security_alert(exc.code, detail=exc.detail, recorder=recorder)
            recorder.add("tool.result", tool=name, ok=False, error_code=exc.code)
            get_metrics().incr("agent_tool_results_total", tool=name, status="blocked")
        except ProtocolError as exc:
            error_code = exc.code
            result_text = f"工具参数不符合契约：{exc.code}。请修正参数后重试。"
            recorder.add("tool.result", tool=name, ok=False, error_code=exc.code)
            get_metrics().incr("agent_tool_results_total", tool=name, status="protocol_error")
        except ToolExecutionError as exc:
            error_code = exc.code
            result_text = f"工具执行失败！错误: {exc}。请修正参数后重试。"
            recorder.add("tool.result", tool=name, ok=False, error_code=exc.code)
            get_metrics().incr("agent_tool_results_total", tool=name, status="tool_error")
        except TimeoutError:
            error_code = "TOOL_TIMEOUT"
            result_text = "工具执行失败！错误: 调用超时。请稍后重试。"
            recorder.add("tool.result", tool=name, ok=False, error_code=error_code)
            get_metrics().incr("agent_tool_results_total", tool=name, status="timeout")
        except Exception as exc:  # noqa: BLE001 - 未预期异常也必须降级，保证 Agent 可继续
            error_code = "TOOL_EXECUTION_FAILED"
            result_text = f"工具执行失败！错误: {type(exc).__name__}。请修正参数后重试。"
            recorder.add("tool.result", tool=name, ok=False, error_code=error_code)
            get_metrics().incr("agent_tool_results_total", tool=name, status="error")

    duration_ms = round((time.perf_counter() - started) * 1000, 3)
    get_metrics().observe("agent_tool_duration_ms", duration_ms, tool=name)
    return ToolCallRecord(
        index=index,
        step=step,
        name=name,
        arguments=arguments,
        ok=ok,
        result_preview=result_text,
        error_code=error_code,
        duration_ms=duration_ms,
    )


async def _run_loop(
    *,
    query: str,
    model: ChatModel,
    session: ToolSession,
    settings: Settings,
    policy: SecurityPolicy,
    recorder: TraceRecorder,
) -> AgentRunResult:
    """执行 ReAct 循环（已完成输入校验）。"""
    started = time.perf_counter()
    metrics = get_metrics()

    # 1) 工具发现 + 权限过滤 + 契约一致性校验
    remote_tools = await session.list_tools()
    advertised_tools: list[McpServerTool] = []
    for tool in remote_tools:
        if tool.name not in policy.allowed_tools:
            # 服务端暴露了未授权工具：不广告给模型，并记录高危告警
            emit_security_alert("TOOL_NOT_ADVERTISED", detail={"tool": tool.name}, recorder=recorder)
            continue
        advertised_tools.append(tool)

    bundle = load_contract_bundle()
    for tool in advertised_tools:
        contract = bundle.tool(tool.name)  # 未在契约中声明会抛 ProtocolError
        assert_schema_compatible(tool.input_schema, contract.input_schema)

    advertised_names = frozenset(tool.name for tool in advertised_tools)
    openai_tools = build_openai_tools(advertised_tools)

    messages: list[dict[str, Any]] = [{"role": "user", "content": query}]
    budget = ToolCallBudget(policy.max_tool_calls)
    limiter = RateLimiter(policy.rate_limit_calls, policy.rate_limit_window_seconds)
    steps: list[AgentStepRecord] = []
    tool_records: list[ToolCallRecord] = []
    call_index = 0

    for step_no in range(1, settings.max_agent_steps + 1):
        step_started = time.perf_counter()
        with span(recorder, "agent.step", step=step_no):
            recorder.add("agent.step", step=step_no)
            metrics.incr("agent_llm_calls_total")
            recorder.add(
                "llm.request",
                step=step_no,
                message_count=len(messages),
                tool_count=len(openai_tools),
            )
            message = await model.complete(messages, openai_tools)
            recorder.add(
                "llm.response",
                step=step_no,
                tool_calls=[call.name for call in message.tool_calls],
                has_content=bool(message.content),
            )

            # 没有工具调用 → 收敛，输出最终答案
            if not message.tool_calls:
                answer = sanitize_tool_output(message.content or "", policy.max_tool_output_chars)
                steps.append(
                    AgentStepRecord(
                        index=step_no,
                        status="final",
                        duration_ms=round((time.perf_counter() - step_started) * 1000, 3),
                    )
                )
                recorder.add("agent.final", step=step_no, answer_preview=answer[:200])
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                metrics.incr("agent_runs_total", status="completed")
                metrics.observe("agent_steps", len(steps))
                metrics.observe("agent_duration_ms", duration_ms)
                return AgentRunResult(
                    trace_id=recorder.trace_id,
                    status="completed",
                    answer=answer,
                    steps=steps,
                    tool_calls=tool_records,
                    duration_ms=duration_ms,
                    metrics={
                        "steps": len(steps),
                        "tool_calls": len(tool_records),
                        "llm_calls": len(steps),
                    },
                )

            # 有工具调用 → 记录助手消息，再逐个执行
            messages.append(_assistant_message(message))
            step_tool_names: list[str] = []
            for tool_call in message.tool_calls:
                call_index += 1
                record = await _execute_tool_call(
                    tool_call=tool_call,
                    step=step_no,
                    index=call_index,
                    session=session,
                    advertised=advertised_names,
                    policy=policy,
                    budget=budget,
                    limiter=limiter,
                    timeout_seconds=settings.tool_timeout_seconds,
                    recorder=recorder,
                )
                tool_records.append(record)
                step_tool_names.append(record.name)
                # 无论成功失败都把结果写回历史，让模型下一轮能自我修正
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": record.result_preview})

            steps.append(
                AgentStepRecord(
                    index=step_no,
                    tool_names=step_tool_names,
                    status="tool_calls",
                    duration_ms=round((time.perf_counter() - step_started) * 1000, 3),
                )
            )

    # 达到最大步数仍未收敛：主动熔断，防止 Token / 资源被耗尽
    duration_ms = round((time.perf_counter() - started) * 1000, 3)
    recorder.add("agent.max_steps", limit=settings.max_agent_steps, steps=len(steps))
    metrics.incr("agent_runs_total", status="max_steps")
    metrics.observe("agent_steps", len(steps))
    metrics.observe("agent_duration_ms", duration_ms)
    # 把熔断前的部分结果附在异常上，评测层仍可统计已执行的工具与步骤
    partial = AgentRunResult(
        trace_id=recorder.trace_id,
        status="max_steps",
        answer="",
        steps=steps,
        tool_calls=tool_records,
        duration_ms=duration_ms,
        metrics={"steps": len(steps), "tool_calls": len(tool_records)},
    )
    raise AgentMaxStepsError(settings.max_agent_steps, partial_result=partial)


async def run_agent(
    user_query: str,
    *,
    model: ChatModel | None = None,
    session: ToolSession | None = None,
    settings: Settings | None = None,
    recorder: TraceRecorder | None = None,
    policy: SecurityPolicy | None = None,
) -> AgentRunResult:
    """执行一次完整 Agent 运行。

    参数全部可注入，默认行为与线上一致：
    - ``model=None`` 时使用 OpenAI 兼容客户端；
    - ``session=None`` 时连接 ``settings.mcp_streamable_url``；
    - ``recorder=None`` 时自动创建 Trace，并在配置了 ``trace_file`` 时落盘。

    :raises SecurityViolationError: 用户输入命中安全规则
    :raises AgentMaxStepsError: 超过最大步数
    :raises MCPConnectionError: MCP 连接/握手失败
    """
    resolved_settings = settings or get_settings()
    resolved_policy = policy or resolved_settings.security_policy()
    # 是否由本函数负责创建/落盘 Trace：调用方传入 recorder 时（评测层）由调用方管理
    owns_recorder = recorder is None
    recorder = recorder or TraceRecorder()
    started = time.perf_counter()

    try:
        try:
            with trace_scope(recorder):
                with span(recorder, "agent.run", max_steps=resolved_settings.max_agent_steps):
                    # 输入校验放在 trace 内部：即使被拦截也留下证据，便于安全审计
                    try:
                        query = sanitize_user_input(user_query, resolved_policy)
                    except SecurityViolationError as exc:
                        emit_security_alert(exc.code, detail=exc.detail, recorder=recorder)
                        raise
                    resolved_model = model or OpenAIChatModel.from_settings(resolved_settings)
                    if session is None:
                        async with open_mcp_session(resolved_settings.mcp_streamable_url) as remote:
                            result = await _run_loop(
                                query=query,
                                model=resolved_model,
                                session=remote,
                                settings=resolved_settings,
                                policy=resolved_policy,
                                recorder=recorder,
                            )
                    else:
                        result = await _run_loop(
                            query=query,
                            model=resolved_model,
                            session=session,
                            settings=resolved_settings,
                            policy=resolved_policy,
                            recorder=recorder,
                        )
                    result.duration_ms = round((time.perf_counter() - started) * 1000, 3)
                    return result
        except SecurityViolationError:
            get_metrics().incr("agent_runs_total", status="blocked")
            raise
        except AgentMaxStepsError:
            # 指标已在 _run_loop 内记录，这里只负责向上传播
            raise
        except MCPDemoError:
            get_metrics().incr("agent_runs_total", status="failed")
            raise
        except Exception:
            get_metrics().incr("agent_runs_total", status="failed")
            raise
    finally:
        if owns_recorder and resolved_settings.trace_file:
            recorder.write_jsonl(resolved_settings.trace_file)


async def run_mcp_agent(user_query: str | None = None) -> str:
    """兼容入口：返回最终回答文本。"""
    result = await run_agent(user_query or DEFAULT_QUERY)
    return result.answer


__all__ = [
    "DEFAULT_QUERY",
    "ChatModel",
    "MCPToolSession",
    "ModelMessage",
    "ModelToolCall",
    "OpenAIChatModel",
    "ScriptedChatModel",
    "ToolSession",
    "message_from_mapping",
    "open_mcp_session",
    "run_agent",
    "run_mcp_agent",
]
