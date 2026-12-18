"""单元测试层：异常体系。"""

from __future__ import annotations

from mcp_demo.exceptions import (
    AgentMaxStepsError,
    MCPDemoError,
    ModelResponseError,
    ProtocolError,
    SecurityViolationError,
    ToolExecutionError,
    ToolNotFoundError,
)


def test_tool_execution_error_fields() -> None:
    error = ToolExecutionError("add", {"a": 1}, "boom")
    assert error.tool_name == "add"
    assert error.code == "TOOL_EXECUTION_FAILED"
    assert "add" in str(error)
    assert isinstance(error, MCPDemoError)


def test_tool_not_found_error_code() -> None:
    error = ToolNotFoundError("missing", {})
    assert error.code == "TOOL_NOT_FOUND"


def test_protocol_error_code() -> None:
    error = ProtocolError("bad", code="CUSTOM")
    assert error.code == "CUSTOM"


def test_security_violation_fields() -> None:
    error = SecurityViolationError("PROMPT_INJECTION", "blocked", detail={"field": "name"})
    assert error.code == "PROMPT_INJECTION"
    assert error.detail == {"field": "name"}
    assert "PROMPT_INJECTION" in str(error)


def test_agent_max_steps_partial_result() -> None:
    error = AgentMaxStepsError(3, partial_result={"steps": 3})
    assert error.max_steps == 3
    assert error.partial_result == {"steps": 3}


def test_model_response_error_default_code() -> None:
    error = ModelResponseError("empty choices")
    assert error.code == "MODEL_RESPONSE_INVALID"
