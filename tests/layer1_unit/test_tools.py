"""单元测试层：工具实现与本地会话。"""

from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import BaseModel

from mcp_demo.exceptions import ProtocolError, SecurityViolationError, ToolExecutionError, ToolNotFoundError
from mcp_demo.tools import (
    TOOL_SPECS,
    LocalToolSession,
    describe_tools,
    invoke_tool,
    tool_names,
)


def test_invoke_hello() -> None:
    outcome = invoke_tool("hello_sse", {"name": "  王五  "})
    assert outcome.value == "✅ Hello 王五, MCP Streamable-HTTP 调用成功!"
    assert outcome.text == outcome.value


def test_invoke_add() -> None:
    outcome = invoke_tool("add", {"a": 123, "b": 456})
    assert outcome.value == 579
    assert outcome.text == "579"


def test_unknown_tool() -> None:
    with pytest.raises(ToolNotFoundError) as exc_info:
        invoke_tool("not-exists", {})
    assert exc_info.value.code == "TOOL_NOT_FOUND"


def test_security_validation_precedes_handler() -> None:
    with pytest.raises(SecurityViolationError) as exc_info:
        invoke_tool("hello_sse", {"name": ""})
    assert exc_info.value.code == "TOOL_ARGUMENT_EMPTY"


def test_extra_argument_rejected() -> None:
    with pytest.raises(SecurityViolationError) as exc_info:
        invoke_tool("add", {"a": 1, "b": 2, "extra": 3})
    assert exc_info.value.code == "TOOL_ARGUMENT_UNEXPECTED"


def test_pydantic_validation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    class StrictName(BaseModel):
        name: int

    monkeypatch.setitem(TOOL_SPECS, "hello_sse", replace(TOOL_SPECS["hello_sse"], args_model=StrictName))
    with pytest.raises(ToolExecutionError) as exc_info:
        invoke_tool("hello_sse", {"name": "王五"})
    assert exc_info.value.code == "TOOL_ARGUMENT_INVALID"


def test_handler_exception_wrapped(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(args: object) -> object:
        raise RuntimeError("handler boom")

    monkeypatch.setitem(TOOL_SPECS, "add", replace(TOOL_SPECS["add"], handler=boom))
    with pytest.raises(ToolExecutionError) as exc_info:
        invoke_tool("add", {"a": 1, "b": 2})
    assert "handler boom" in str(exc_info.value)


def test_output_schema_violation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(TOOL_SPECS, "add", replace(TOOL_SPECS["add"], handler=lambda args: "not-int"))
    with pytest.raises(ProtocolError) as exc_info:
        invoke_tool("add", {"a": 1, "b": 2})
    assert exc_info.value.code == "TOOL_OUTPUT_SCHEMA_INVALID"


def test_describe_tools_contract() -> None:
    tools = describe_tools()
    assert {tool.name for tool in tools} == {"hello_sse", "add"}
    assert all(tool.description for tool in tools)
    assert set(tool_names()) == {"hello_sse", "add"}


async def test_local_tool_session() -> None:
    session = LocalToolSession()
    tools = await session.list_tools()
    assert {tool.name for tool in tools} == {"hello_sse", "add"}
    assert await session.call_tool("add", {"a": 2, "b": 3}) == "5"
    assert session.calls == [("add", {"a": 2, "b": 3})]
