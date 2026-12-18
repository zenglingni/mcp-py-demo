"""可观测性层：Trace 完整性、指标埋点、并发隔离与日志脱敏。"""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

from mcp_demo.agent import ScriptedChatModel, run_agent
from mcp_demo.config import Settings
from mcp_demo.logging_setup import configure_logging, get_logger
from mcp_demo.security import SecurityPolicy
from mcp_demo.telemetry import TraceRecorder, get_metrics, get_trace_id, read_trace
from mcp_demo.tools import LocalToolSession


def _script() -> list[dict[str, Any]]:
    return [
        {"content": None, "tool_calls": [{"name": "hello_sse", "arguments": {"name": "王五"}}]},
        {"content": None, "tool_calls": [{"name": "add", "arguments": {"a": 123, "b": 456}}]},
        {"content": "已经跟王五打过招呼，123 + 456 = 579", "tool_calls": []},
    ]


async def _run(
    settings: Settings,
    policy: SecurityPolicy,
    recorder: TraceRecorder | None,
) -> Any:
    return await run_agent(
        "帮我跟王五打个招呼，再计算 123 + 456",
        model=ScriptedChatModel(_script()),
        session=LocalToolSession(policy=policy),
        settings=settings,
        policy=policy,
        recorder=recorder,
    )


async def test_trace_is_complete_and_ordered(settings: Settings, policy: SecurityPolicy) -> None:
    recorder = TraceRecorder()
    result = await _run(settings, policy, recorder)
    events = recorder.events
    assert events[0].event == "trace.start"
    assert events[-1].event == "trace.end"
    assert [event.seq for event in events] == list(range(len(events)))
    assert all(event.trace_id == result.trace_id for event in events)

    names = [event.event for event in events]
    for required in ("llm.request", "llm.response", "tool.call", "tool.result", "agent.final"):
        assert required in names

    # 父子关系：所有 span 的 parent 要么是根 span，要么是已出现的 span
    span_ids = {event.span_id for event in events if event.event == "span.start"}
    for event in events:
        if event.event == "span.start" and event.parent_span_id is not None:
            assert event.parent_span_id == recorder.root_span_id or event.parent_span_id in span_ids


async def test_metrics_are_recorded(settings: Settings, policy: SecurityPolicy) -> None:
    await _run(settings, policy, TraceRecorder())
    snapshot = get_metrics().snapshot()
    assert snapshot["counters"]["agent_llm_calls_total"] == 3
    assert snapshot["counters"]["agent_runs_total{status=completed}"] == 1
    # 指标 key 的标签按字母序拼接，断言时必须使用稳定顺序
    assert snapshot["counters"]["agent_tool_results_total{status=ok,tool=hello_sse}"] == 1
    assert snapshot["counters"]["agent_tool_results_total{status=ok,tool=add}"] == 1
    assert snapshot["histograms"]["agent_steps"]["count"] == 1
    assert snapshot["histograms"]["agent_steps"]["max"] == 3


async def test_concurrent_runs_do_not_mix_traces(settings: Settings, policy: SecurityPolicy) -> None:
    first_recorder = TraceRecorder()
    second_recorder = TraceRecorder()
    first, second = await asyncio.gather(
        _run(settings, policy, first_recorder),
        _run(settings, policy, second_recorder),
    )
    assert first.trace_id != second.trace_id
    assert {event.trace_id for event in first_recorder.events} == {first_recorder.trace_id}
    assert {event.trace_id for event in second_recorder.events} == {second_recorder.trace_id}
    assert get_trace_id() is None


async def test_trace_file_is_written(tmp_path: Path, settings: Settings, policy: SecurityPolicy) -> None:
    trace_file = tmp_path / "traces" / "agent.jsonl"
    traced_settings = settings.model_copy(update={"trace_file": str(trace_file)})
    # 不传 recorder，验证 run_agent 会自行创建并落盘 Trace
    result = await _run(traced_settings, policy, None)
    assert result.trace_id
    assert trace_file.exists()
    events = read_trace(trace_file)
    assert events[0]["event"] == "trace.start"
    assert events[-1]["event"] == "trace.end"


def test_trace_redacts_secret_text() -> None:
    recorder = TraceRecorder()
    recorder.add("tool.result", preview="leaked sk-abcdef123456")
    assert "sk-abcdef123456" not in json.dumps(recorder.to_dicts(), ensure_ascii=False)


async def test_logs_include_trace_context(settings: Settings, policy: SecurityPolicy) -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", fmt="json", stream=stream, force=True)
    logger = get_logger("tests")
    recorder = TraceRecorder()
    result = await _run(settings, policy, recorder)
    logger.info("done")
    lines = [json.loads(line) for line in stream.getvalue().splitlines() if line.strip()]
    assert lines[-1]["message"] == "done"
    # 日志上下文已退出，trace_id 为占位符；但运行期间的工具日志应携带 trace_id
    assert any(item["trace_id"] == result.trace_id for item in lines)
