"""单元测试层：协议契约与 JSON-RPC 模型。"""

from __future__ import annotations

import pytest

from mcp_demo.contracts import (
    AgentRunResult,
    AgentStepRecord,
    ToolCallRecord,
    assert_schema_compatible,
    build_openai_tools,
    clear_contract_cache,
    load_contract_bundle,
    parse_tool_arguments,
    validate_input_schema,
    validate_jsonrpc_error,
    validate_jsonrpc_request,
    validate_jsonrpc_response,
    validate_tool_arguments,
    validate_tool_output,
)
from mcp_demo.exceptions import ProtocolError


def test_load_contract_bundle() -> None:
    bundle = load_contract_bundle()
    assert bundle.server.name == "demo-mcp-server"
    assert bundle.server.version == "2.0.0"
    assert bundle.tool_names == frozenset({"hello_sse", "add"})
    assert bundle.protocol_version


def test_contract_missing_tool() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        load_contract_bundle().tool("not-exists")
    assert exc_info.value.code == "TOOL_CONTRACT_MISSING"


def test_contract_cache_clear() -> None:
    first = load_contract_bundle()
    assert load_contract_bundle() is first
    clear_contract_cache()
    assert load_contract_bundle() is not first


def test_validate_input_schema_rejects_invalid() -> None:
    with pytest.raises(ProtocolError) as exc_info:
        validate_input_schema({"type": "not-a-type"})
    assert exc_info.value.code == "SCHEMA_INVALID"


def test_schema_compatible_success() -> None:
    contract = load_contract_bundle().tool("add")
    actual = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "title": "addArguments",
    }
    assert_schema_compatible(actual, contract.input_schema)


@pytest.mark.parametrize(
    "actual",
    [
        {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "b"]},
        {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
        {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["a", "b"]},
        {"type": "array"},
    ],
)
def test_schema_compatible_failures(actual: dict) -> None:
    contract = load_contract_bundle().tool("add")
    with pytest.raises(ProtocolError):
        assert_schema_compatible(actual, contract.input_schema)


def test_validate_tool_arguments_schema() -> None:
    contract = load_contract_bundle().tool("add")
    validate_tool_arguments(contract, {"a": 1, "b": 2})
    with pytest.raises(ProtocolError) as exc_info:
        validate_tool_arguments(contract, {"a": 1, "b": 2, "extra": True})
    assert exc_info.value.code == "TOOL_ARGUMENT_SCHEMA_INVALID"


def test_validate_tool_output_schema() -> None:
    contract = load_contract_bundle().tool("add")
    validate_tool_output(contract, 3)
    with pytest.raises(ProtocolError) as exc_info:
        validate_tool_output(contract, "3")
    assert exc_info.value.code == "TOOL_OUTPUT_SCHEMA_INVALID"


def test_jsonrpc_request_validation() -> None:
    request = validate_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert request.method == "tools/list"
    with pytest.raises(ProtocolError) as exc_info:
        validate_jsonrpc_request({"jsonrpc": "1.0", "method": "x"})
    assert exc_info.value.code == "JSONRPC_REQUEST_INVALID"
    with pytest.raises(ProtocolError):
        validate_jsonrpc_request({"jsonrpc": "2.0", "method": ""})


def test_jsonrpc_response_result_or_error() -> None:
    result = validate_jsonrpc_response({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
    assert result.result == {"ok": True}
    error = validate_jsonrpc_response({"jsonrpc": "2.0", "id": 1, "error": {"code": -32600, "message": "bad"}})
    assert error.error is not None and error.error.code == -32600
    with pytest.raises(ProtocolError):
        validate_jsonrpc_response({"jsonrpc": "2.0", "id": 1})
    with pytest.raises(ProtocolError):
        validate_jsonrpc_response({"jsonrpc": "2.0", "id": 1, "result": 1, "error": {"code": 1, "message": "x"}})


def test_jsonrpc_error_validation() -> None:
    error = validate_jsonrpc_error({"code": -32601, "message": "not found"})
    assert error.code == -32601
    with pytest.raises(ProtocolError):
        validate_jsonrpc_error({"code": "bad", "message": "x"})


def test_build_openai_tools_default_schema() -> None:
    from mcp_demo.contracts import McpServerTool

    tools = build_openai_tools([McpServerTool(name="noop", description="", input_schema={})])
    assert tools[0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_parse_tool_arguments_variants() -> None:
    assert parse_tool_arguments({"a": 1}) == {"a": 1}
    assert parse_tool_arguments('{"a": 1}') == {"a": 1}
    for raw in ["not-json", "[1,2]", 3]:
        with pytest.raises(ProtocolError) as exc_info:
            parse_tool_arguments(raw)
        assert exc_info.value.code == "INVALID_TOOL_ARGUMENTS"


def test_agent_run_result_properties() -> None:
    result = AgentRunResult(
        trace_id="t",
        status="completed",
        answer="ok",
        steps=[AgentStepRecord(index=1, status="final")],
        tool_calls=[
            ToolCallRecord(index=1, step=1, name="add", arguments={}, ok=True, result_preview="3"),
            ToolCallRecord(
                index=2,
                step=1,
                name="hello_sse",
                arguments={},
                ok=False,
                result_preview="bad",
                error_code="TOOL_ARGUMENT_EMPTY",
            ),
        ],
    )
    assert result.executed_tools == ["add"]
    assert result.attempted_tools == ["add", "hello_sse"]
    assert result.error_codes == ["TOOL_ARGUMENT_EMPTY"]
