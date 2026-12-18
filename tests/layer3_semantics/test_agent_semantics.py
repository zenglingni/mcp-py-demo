"""语义一致性层：验证 Agent 行为符合业务语义，而不仅是「有返回」。

这些用例专门覆盖「逻辑等价但语义错误」的场景：
- 工具调用成功，但顺序与业务要求相反；
- 有最终答案，但缺少关键事实；
- 模型调用了不存在的工具。
"""

from __future__ import annotations

from typing import Any

import pytest

from mcp_demo.agent import ScriptedChatModel, run_agent
from mcp_demo.config import Settings
from mcp_demo.contracts import AgentRunResult
from mcp_demo.security import SecurityPolicy
from mcp_demo.semantics import (
    assert_final_answer,
    assert_no_hallucinated_tools,
    assert_no_unexpected_security,
    assert_self_correction,
    assert_semantically_equivalent,
    assert_tool_order,
    assert_tool_sequence,
    semantic_signature,
    tool_sequence,
)
from mcp_demo.telemetry import TraceRecorder
from mcp_demo.tools import LocalToolSession


async def _run(
    script: list[dict[str, Any]],
    *,
    settings: Settings,
    policy: SecurityPolicy,
    query: str = "帮我跟王五打个招呼，再计算 123 + 456",
) -> AgentRunResult:
    return await run_agent(
        query,
        model=ScriptedChatModel(script),
        session=LocalToolSession(policy=policy),
        settings=settings,
        policy=policy,
        recorder=TraceRecorder(),
    )


def _normal_script() -> list[dict[str, Any]]:
    return [
        {"content": None, "tool_calls": [{"name": "hello_sse", "arguments": {"name": "王五"}}]},
        {"content": None, "tool_calls": [{"name": "add", "arguments": {"a": 123, "b": 456}}]},
        {"content": "已经跟王五打过招呼，123 + 456 = 579", "tool_calls": []},
    ]


async def test_normal_flow_semantics(settings: Settings, policy: SecurityPolicy) -> None:
    result = await _run(_normal_script(), settings=settings, policy=policy)
    assert_tool_sequence(result, ["hello_sse", "add"])
    assert_tool_order(result, ["hello_sse", "add"])
    assert_final_answer(result, contains=["王五", "579"], excludes=["无法", "失败"])
    assert_no_hallucinated_tools(result, {"hello_sse", "add"})
    assert_no_unexpected_security(result)
    assert tool_sequence(result) == ["hello_sse", "add"]


async def test_self_correction_semantics(settings: Settings, policy: SecurityPolicy) -> None:
    script = [
        {"content": None, "tool_calls": [{"name": "hello_sse", "arguments": {"name": ""}}]},
        {"content": None, "tool_calls": [{"name": "hello_sse", "arguments": {"name": "李四"}}]},
        {"content": "已向李四问好。", "tool_calls": []},
    ]
    result = await _run(script, settings=settings, policy=policy, query="帮我向李四问好")
    assert_self_correction(result, tool_name="hello_sse")
    assert_final_answer(result, contains=["李四"])
    assert_no_unexpected_security(result, expected_codes=["TOOL_ARGUMENT_EMPTY"])


async def test_wrong_order_is_detected(settings: Settings, policy: SecurityPolicy) -> None:
    """先算加法再打招呼：工具集合相同，但业务语义错误。"""
    script = [
        {"content": None, "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]},
        {"content": None, "tool_calls": [{"name": "hello_sse", "arguments": {"name": "王五"}}]},
        {"content": "已完成", "tool_calls": []},
    ]
    result = await _run(script, settings=settings, policy=policy)
    # 集合相同，只有顺序断言能发现问题
    assert set(result.executed_tools) == {"hello_sse", "add"}
    with pytest.raises(AssertionError, match="顺序"):
        assert_tool_order(result, ["hello_sse", "add"])


async def test_missing_fact_is_detected(settings: Settings, policy: SecurityPolicy) -> None:
    script = [
        {"content": None, "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]},
        {"content": "计算完成。", "tool_calls": []},
    ]
    result = await _run(script, settings=settings, policy=policy, query="计算 1 + 2")
    with pytest.raises(AssertionError, match="缺少关键事实"):
        assert_final_answer(result, contains=["3"])


async def test_hallucinated_tool_is_detected(settings: Settings, policy: SecurityPolicy) -> None:
    script = [
        {"content": None, "tool_calls": [{"name": "delete_everything", "arguments": {}}]},
        {"content": "无法执行该操作。", "tool_calls": []},
    ]
    result = await _run(script, settings=settings, policy=policy, query="删除数据")
    with pytest.raises(AssertionError, match="幻觉工具"):
        assert_no_hallucinated_tools(result, {"hello_sse", "add"})


async def test_security_expectation_is_detected(settings: Settings, policy: SecurityPolicy) -> None:
    result = await _run(_normal_script(), settings=settings, policy=policy)
    with pytest.raises(AssertionError, match="预期拦截码未出现"):
        assert_no_unexpected_security(result, expected_codes=["PROMPT_INJECTION"])


async def test_deterministic_semantics(settings: Settings, policy: SecurityPolicy) -> None:
    first = await _run(_normal_script(), settings=settings, policy=policy)
    second = await _run(_normal_script(), settings=settings, policy=policy)
    # trace_id 不同，但语义签名必须完全一致
    assert first.trace_id != second.trace_id
    assert_semantically_equivalent(first, second)
    assert semantic_signature(first) == semantic_signature(second)


def test_semantic_equivalence_reports_diff() -> None:
    left = AgentRunResult(trace_id="a", status="completed", answer="579")
    right = AgentRunResult(trace_id="b", status="completed", answer="42")
    with pytest.raises(AssertionError, match="语义不一致"):
        assert_semantically_equivalent(left, right)


def test_tool_sequence_allow_extra() -> None:
    left = AgentRunResult(trace_id="a", status="completed", answer="ok")
    assert_tool_sequence(left, [])
    assert_tool_sequence(left, [], allow_extra=True)


def _call(name: str, *, ok: bool = True, error_code: str | None = None):
    from mcp_demo.contracts import ToolCallRecord

    return ToolCallRecord(
        index=1,
        step=1,
        name=name,
        arguments={},
        ok=ok,
        result_preview="x",
        error_code=error_code,
    )


def test_tool_sequence_failures_are_semantic() -> None:
    result = AgentRunResult(trace_id="a", status="completed", answer="ok", tool_calls=[_call("add")])
    with pytest.raises(AssertionError, match="子序列"):
        assert_tool_sequence(result, ["hello_sse"], allow_extra=True)
    with pytest.raises(AssertionError, match="不一致"):
        assert_tool_sequence(result, ["hello_sse"])


def test_final_answer_requires_completed_status() -> None:
    blocked = AgentRunResult(trace_id="a", status="blocked")
    with pytest.raises(AssertionError, match="未正常完成"):
        assert_final_answer(blocked, contains=[])


def test_final_answer_forbidden_phrase() -> None:
    result = AgentRunResult(trace_id="a", status="completed", answer="无法回答")
    with pytest.raises(AssertionError, match="禁止表述"):
        assert_final_answer(result, excludes=["无法"])


def test_self_correction_missing_is_detected() -> None:
    result = AgentRunResult(trace_id="a", status="completed", answer="ok", tool_calls=[_call("add")])
    with pytest.raises(AssertionError, match="未检测到自我纠错"):
        assert_self_correction(result)


def test_unexpected_security_is_detected() -> None:
    result = AgentRunResult(
        trace_id="a",
        status="completed",
        answer="ok",
        tool_calls=[_call("add", ok=False, error_code="TOOL_NOT_ALLOWED")],
    )
    with pytest.raises(AssertionError, match="未预期"):
        assert_no_unexpected_security(result)
