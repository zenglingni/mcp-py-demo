"""协议规范层：版本化接口契约 + JSON Schema 校验 + JSON-RPC 报文模型。

这一层解决三个问题：
1. **契约漂移**：``contracts.json`` 是工具接口的唯一事实来源；
   协议测试会把 FastMCP 实际生成的 Schema 与契约逐项比对，任何字段变更都会让 CI 失败。
2. **入参出参校验**：所有工具参数在执行前经过 JSON Schema 校验，
   输出结果也会按 ``outputSchema`` 断言，避免「能跑但返回结构变了」的隐性回归。
3. **协议一致性**：用 Pydantic 建模 JSON-RPC 2.0 请求/响应，
   非法报文在进入业务逻辑前就被拒绝，而不是靠 ``dict.get`` 到处判空。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic import ValidationError as PydanticValidationError

from .exceptions import ProtocolError

# ============================================================================
# 1. 版本化工具契约
# ============================================================================


class McpServerInfo(BaseModel):
    """服务端身份信息，与 ``initialize`` 响应中的 serverInfo 对应。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str


class ToolContract(BaseModel):
    """单个工具的接口契约。"""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    name: str
    description: str
    input_schema: dict[str, Any] = Field(alias="inputSchema")
    output_schema: dict[str, Any] = Field(alias="outputSchema")
    annotations: dict[str, Any] = Field(default_factory=dict)


class ContractBundle(BaseModel):
    """整份契约文件。"""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    protocol_version: str = Field(alias="protocolVersion")
    server: McpServerInfo
    tools: list[ToolContract]

    def tool(self, name: str) -> ToolContract:
        """按名称取工具契约，不存在时抛出协议异常。"""
        for contract in self.tools:
            if contract.name == name:
                return contract
        raise ProtocolError(f"契约中不存在工具 {name}", code="TOOL_CONTRACT_MISSING")

    @property
    def tool_names(self) -> frozenset[str]:
        return frozenset(contract.name for contract in self.tools)


@lru_cache(maxsize=1)
def load_contract_bundle(path: str | Path | None = None) -> ContractBundle:
    """加载契约文件（默认读取包内 ``contracts.json``）。

    使用缓存避免每次工具调用都读磁盘；测试修改契约后可调用
    :func:`clear_contract_cache` 重新加载。
    """
    contract_path = Path(path) if path is not None else Path(__file__).with_name("contracts.json")
    try:
        raw = json.loads(contract_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProtocolError(f"契约文件不存在: {contract_path}", code="CONTRACT_FILE_MISSING") from exc
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"契约文件不是合法 JSON: {exc}", code="CONTRACT_FILE_INVALID") from exc
    try:
        return ContractBundle.model_validate(raw)
    except PydanticValidationError as exc:
        raise ProtocolError(f"契约文件结构非法: {exc}", code="CONTRACT_FILE_INVALID") from exc


def clear_contract_cache() -> None:
    """清空契约缓存，测试专用。"""
    load_contract_bundle.cache_clear()


# ============================================================================
# 2. Schema 校验
# ============================================================================


def validate_input_schema(schema: Mapping[str, Any]) -> None:
    """校验 Schema 本身是否合法（防止契约写错导致校验器失效）。"""
    try:
        Draft202012Validator.check_schema(dict(schema))
    except SchemaError as exc:
        raise ProtocolError(f"JSON Schema 非法: {exc.message}", code="SCHEMA_INVALID") from exc


def assert_schema_compatible(actual: Mapping[str, Any], expected: Mapping[str, Any]) -> None:
    """断言「运行时生成的 Schema」与「契约 Schema」兼容。

    比较范围刻意收窄到：类型、required 集合、每个已声明属性的类型。
    不比较 ``title`` / ``description`` / ``additionalProperties`` 等呈现细节，
    避免 FastMCP 升级导致的无关噪声；真正的业务约束由安全层与 Pydantic 模型保证。
    """
    if actual.get("type") != "object" or expected.get("type") != "object":
        raise ProtocolError("工具参数 Schema 必须都是 object 类型", code="CONTRACT_SCHEMA_MISMATCH")

    actual_required = set(actual.get("required", []))
    expected_required = set(expected.get("required", []))
    if actual_required != expected_required:
        raise ProtocolError(
            f"required 字段不一致: actual={sorted(actual_required)} expected={sorted(expected_required)}",
            code="CONTRACT_SCHEMA_MISMATCH",
        )

    actual_props: Mapping[str, Any] = actual.get("properties", {})
    expected_props: Mapping[str, Any] = expected.get("properties", {})
    for name, expected_prop in expected_props.items():
        if name not in actual_props:
            raise ProtocolError(f"契约字段 {name} 未在运行时 Schema 中出现", code="CONTRACT_SCHEMA_MISMATCH")
        if actual_props[name].get("type") != expected_prop.get("type"):
            raise ProtocolError(
                f"字段 {name} 类型不一致: actual={actual_props[name].get('type')} "
                f"expected={expected_prop.get('type')}",
                code="CONTRACT_SCHEMA_MISMATCH",
            )


def validate_tool_arguments(contract: ToolContract, arguments: Mapping[str, Any]) -> None:
    """按契约校验工具入参。

    JSON Schema 是运行期最后一道入参防线：即使 LLM 生成幻觉字段、
    类型错误或越界值，也会在这里被拒绝。
    """
    validate_input_schema(contract.input_schema)
    validator = Draft202012Validator(contract.input_schema)
    errors = sorted(validator.iter_errors(dict(arguments)), key=lambda item: list(item.absolute_path))
    if errors:
        first = errors[0]
        path = ".".join(str(part) for part in first.absolute_path) or "<root>"
        raise ProtocolError(
            f"工具 {contract.name} 参数不符合 Schema: {path}: {first.message}",
            code="TOOL_ARGUMENT_SCHEMA_INVALID",
        )


def validate_tool_output(contract: ToolContract, value: Any) -> None:
    """按契约校验工具返回值。"""
    validator = Draft202012Validator(contract.output_schema)
    try:
        validator.validate(value)
    except ValidationError as exc:
        raise ProtocolError(
            f"工具 {contract.name} 返回值不符合 Schema: {exc.message}",
            code="TOOL_OUTPUT_SCHEMA_INVALID",
        ) from exc


# ============================================================================
# 3. JSON-RPC 报文模型
# ============================================================================


class JsonRpcError(BaseModel):
    """JSON-RPC 2.0 错误对象。"""

    model_config = ConfigDict(extra="forbid")

    code: int
    message: str
    data: Any = None


class JsonRpcRequest(BaseModel):
    """JSON-RPC 2.0 请求。"""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    method: str = Field(min_length=1)
    params: Any = None


class JsonRpcResponse(BaseModel):
    """JSON-RPC 2.0 响应：result 与 error 必须二选一。"""

    model_config = ConfigDict(extra="forbid")

    jsonrpc: Literal["2.0"] = "2.0"
    id: int | str | None = None
    result: Any = None
    error: JsonRpcError | None = None

    @model_validator(mode="after")
    def _exclusive_result_or_error(self) -> JsonRpcResponse:
        has_result = "result" in self.model_fields_set
        has_error = "error" in self.model_fields_set
        if has_result == has_error:
            raise ValueError("result 与 error 必须且只能出现一个")
        return self


def validate_jsonrpc_request(payload: Mapping[str, Any]) -> JsonRpcRequest:
    """解析并校验请求报文，失败统一转换为协议异常。"""
    try:
        return JsonRpcRequest.model_validate(dict(payload))
    except PydanticValidationError as exc:
        raise ProtocolError(f"非法 JSON-RPC 请求: {exc}", code="JSONRPC_REQUEST_INVALID") from exc


def validate_jsonrpc_response(payload: Mapping[str, Any]) -> JsonRpcResponse:
    """解析并校验响应报文。"""
    try:
        return JsonRpcResponse.model_validate(dict(payload))
    except PydanticValidationError as exc:
        raise ProtocolError(f"非法 JSON-RPC 响应: {exc}", code="JSONRPC_RESPONSE_INVALID") from exc


def validate_jsonrpc_error(payload: Mapping[str, Any]) -> JsonRpcError:
    """校验错误对象（tools/call 失败时 MCP 会返回 isError 内容，这里用于自建网关场景）。"""
    try:
        return JsonRpcError.model_validate(dict(payload))
    except PydanticValidationError as exc:
        raise ProtocolError(f"非法 JSON-RPC 错误对象: {exc}", code="JSONRPC_ERROR_INVALID") from exc


# ============================================================================
# 4. 工具描述与参数解析
# ============================================================================


class McpServerTool(BaseModel):
    """从 MCP ``tools/list`` 归一化后的工具描述。"""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)


def build_openai_tools(tools: Sequence[McpServerTool]) -> list[dict[str, Any]]:
    """把 MCP 工具描述转换成 OpenAI Function Calling 格式。

    MCP 的 ``inputSchema`` 本身就是 JSON Schema，可直接作为 ``parameters``；
    没有工具时返回空列表，调用方据此省略 ``tools`` 字段。
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.input_schema or {"type": "object", "properties": {}},
            },
        }
        for tool in tools
    ]


def parse_tool_arguments(raw: str | Mapping[str, Any] | Any) -> dict[str, Any]:
    """解析 LLM 返回的工具参数。

    LLM 输出属于不可信输入：可能是非法 JSON、JSON 数组、``null``，
    这里统一转换成可读的 :class:`ProtocolError`，由 Agent 反哺给模型自我修正。
    """
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProtocolError(f"工具参数不是合法 JSON: {exc.msg}", code="INVALID_TOOL_ARGUMENTS") from exc
        if not isinstance(parsed, dict):
            raise ProtocolError("工具参数必须是 JSON 对象", code="INVALID_TOOL_ARGUMENTS")
        return parsed
    raise ProtocolError(f"不支持的工具参数类型: {type(raw).__name__}", code="INVALID_TOOL_ARGUMENTS")


# ============================================================================
# 5. Agent 运行结果模型（跨层复用的稳定数据结构）
# ============================================================================

RunStatus = Literal["completed", "max_steps", "blocked", "failed"]


class ToolCallRecord(BaseModel):
    """一次工具调用的结构化结果，评测与语义断言都基于它。"""

    model_config = ConfigDict(extra="forbid")

    index: int
    step: int
    name: str
    arguments: dict[str, Any]
    ok: bool
    result_preview: str
    error_code: str | None = None
    duration_ms: float = 0.0


class AgentStepRecord(BaseModel):
    """一轮 LLM 决策的结构化结果。"""

    model_config = ConfigDict(extra="forbid")

    index: int
    tool_names: list[str] = Field(default_factory=list)
    status: Literal["tool_calls", "final", "error"] = "tool_calls"
    duration_ms: float = 0.0


class AgentRunResult(BaseModel):
    """一次 Agent 运行的完整结果。

    这是可观测性层与评测层之间的稳定契约：
    无论内部实现如何重构，只要该结构不变，上层断言与报告就不需要改。
    """

    model_config = ConfigDict(extra="forbid")

    trace_id: str
    status: RunStatus
    answer: str = ""
    steps: list[AgentStepRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    duration_ms: float = 0.0
    metrics: dict[str, Any] = Field(default_factory=dict)

    @property
    def executed_tools(self) -> list[str]:
        """成功执行的工具序列（失败/被拦截的不算），语义断言使用。"""
        return [call.name for call in self.tool_calls if call.ok]

    @property
    def attempted_tools(self) -> list[str]:
        """所有尝试过的工具序列，用于分析幻觉工具与自我纠错。"""
        return [call.name for call in self.tool_calls]

    @property
    def error_codes(self) -> list[str]:
        """出现过的错误码（含安全拦截码）。"""
        return [call.error_code for call in self.tool_calls if call.error_code]


__all__ = [
    "AgentRunResult",
    "AgentStepRecord",
    "ContractBundle",
    "JsonRpcError",
    "JsonRpcRequest",
    "JsonRpcResponse",
    "McpServerInfo",
    "McpServerTool",
    "ToolCallRecord",
    "ToolContract",
    "assert_schema_compatible",
    "build_openai_tools",
    "clear_contract_cache",
    "load_contract_bundle",
    "parse_tool_arguments",
    "validate_input_schema",
    "validate_jsonrpc_error",
    "validate_jsonrpc_request",
    "validate_jsonrpc_response",
    "validate_tool_arguments",
    "validate_tool_output",
]
