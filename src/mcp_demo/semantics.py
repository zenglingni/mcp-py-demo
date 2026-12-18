"""语义一致性层：把「行为是否符合业务语义」写成可复用断言。

为什么需要这一层：
- 传统单测常断言 ``assert result is not None`` 或 ``assert score == 1``，
  但 Agent 可能「逻辑等价、语义错误」：比如先算加法再打招呼、答非所问、
  工具调用成功但把结果扔掉了。
- 本模块把这类语义要求固化成函数，测试、评测与 CI 门禁共用同一套判断标准，
  避免「测试里写了一版、评测里又写一版」导致标准漂移。

所有断言失败信息都包含 expected / actual，
便于在 CI 日志中直接定位是「模型行为问题」还是「实现回归」。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .contracts import AgentRunResult


def is_subsequence(expected: Sequence[str], actual: Sequence[str]) -> bool:
    """判断 expected 是否为 actual 的子序列（保持相对顺序，允许中间穿插其他元素）。"""
    iterator = iter(actual)
    return all(item in iterator for item in expected)


def tool_sequence(result: AgentRunResult) -> list[str]:
    """成功执行的工具序列。"""
    return result.executed_tools


def assert_tool_sequence(
    result: AgentRunResult,
    expected: Sequence[str],
    *,
    allow_extra: bool = False,
) -> None:
    """断言成功执行的工具序列。

    :param allow_extra: True 时只要求 expected 是子序列（允许模型多做只读查询）；
                        False 时要求完全一致，用于「不应存在多余副作用」的场景。
    """
    actual = tool_sequence(result)
    if allow_extra:
        if not is_subsequence(list(expected), actual):
            raise AssertionError(f"工具序列不符合子序列语义: expected⊆{list(expected)}, actual={actual}")
        return
    if actual != list(expected):
        raise AssertionError(f"工具序列不一致: expected={list(expected)}, actual={actual}")


def assert_tool_order(result: AgentRunResult, expected: Sequence[str]) -> None:
    """断言 expected 中的工具按给定相对顺序出现。"""
    actual = tool_sequence(result)
    if not is_subsequence(list(expected), actual):
        raise AssertionError(f"工具调用顺序不符合语义: expected顺序={list(expected)}, actual={actual}")


def assert_final_answer(
    result: AgentRunResult,
    *,
    contains: Iterable[str] = (),
    excludes: Iterable[str] = (),
) -> None:
    """断言最终答案的语义内容。

    - ``contains``：必须同时包含的关键事实（如人名、计算结果）；
    - ``excludes``：绝不能出现的表述（如「无法回答」「不知道」）。
    """
    if result.status != "completed":
        raise AssertionError(f"运行未正常完成，status={result.status}")
    answer = result.answer
    missing = [keyword for keyword in contains if keyword not in answer]
    if missing:
        raise AssertionError(f"最终答案缺少关键事实: missing={missing}, answer={answer!r}")
    forbidden = [keyword for keyword in excludes if keyword in answer]
    if forbidden:
        raise AssertionError(f"最终答案出现禁止表述: forbidden={forbidden}, answer={answer!r}")


def assert_no_hallucinated_tools(result: AgentRunResult, available: Iterable[str]) -> None:
    """断言模型没有尝试调用不存在的工具。"""
    allowed = set(available)
    hallucinated = [name for name in result.attempted_tools if name not in allowed]
    if hallucinated:
        raise AssertionError(f"检测到幻觉工具调用: {hallucinated}, available={sorted(allowed)}")


def assert_self_correction(result: AgentRunResult, *, tool_name: str | None = None) -> None:
    """断言发生了「失败 → 修正后成功」的自我纠错链路。

    :param tool_name: 限定工具；不传则任意工具失败后同类工具成功即可
    """
    failures: dict[str, int] = {}
    for call in result.tool_calls:
        if not call.ok:
            failures[call.name] = failures.get(call.name, 0) + 1
            continue
        if failures.get(call.name, 0) > 0:
            if tool_name is None or call.name == tool_name:
                return
    raise AssertionError(
        f"未检测到自我纠错链路: tool_name={tool_name}, calls="
        f"{[(call.name, call.ok, call.error_code) for call in result.tool_calls]}"
    )


def assert_no_unexpected_security(result: AgentRunResult, expected_codes: Iterable[str] = ()) -> None:
    """断言安全拦截码与预期一致。

    正常用例不应出现任何安全告警；安全用例则必须出现预期的拦截码，
    防止「碰巧没触发风险」被误判为通过。
    """
    actual = set(result.error_codes)
    expected = set(expected_codes)
    unexpected = actual - expected
    if unexpected:
        raise AssertionError(f"出现未预期的安全/执行错误: {sorted(unexpected)}, 预期={sorted(expected)}")
    missing = expected - actual
    if missing:
        raise AssertionError(f"预期拦截码未出现: {sorted(missing)}, 实际={sorted(actual)}")


def semantic_signature(result: AgentRunResult) -> dict[str, object]:
    """提取与「实现细节」无关的语义签名。

    故意排除 trace_id、duration_ms、result_preview 等运行时噪声，
    用于断言「同样的输入 + 同样的脚本，两次运行语义完全一致」。
    """
    return {
        "status": result.status,
        "tools": tuple(result.executed_tools),
        "attempts": tuple(result.attempted_tools),
        "error_codes": tuple(call.error_code for call in result.tool_calls),
        "steps": len(result.steps),
        "answer": " ".join(result.answer.split()),
    }


def assert_semantically_equivalent(left: AgentRunResult, right: AgentRunResult) -> None:
    """断言两次运行语义等价（可复现性门禁）。"""
    left_signature = semantic_signature(left)
    right_signature = semantic_signature(right)
    if left_signature != right_signature:
        raise AssertionError(f"两次运行语义不一致:\nleft={left_signature}\nright={right_signature}")


__all__ = [
    "assert_final_answer",
    "assert_no_hallucinated_tools",
    "assert_no_unexpected_security",
    "assert_self_correction",
    "assert_semantically_equivalent",
    "assert_tool_order",
    "assert_tool_sequence",
    "is_subsequence",
    "semantic_signature",
    "tool_sequence",
]
