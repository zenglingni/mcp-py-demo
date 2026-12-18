"""单元测试层：Trace 与指标。"""

from __future__ import annotations

from pathlib import Path

import pytest

from mcp_demo.telemetry import (
    MetricsRegistry,
    TraceRecorder,
    get_current_span_id,
    get_metrics,
    get_recorder,
    get_trace_id,
    new_span_id,
    new_trace_id,
    read_trace,
    reset_metrics,
    span,
    trace_scope,
)


def test_trace_scope_records_boundaries() -> None:
    recorder = TraceRecorder()
    with trace_scope(recorder) as active:
        assert active is recorder
        assert get_recorder() is recorder
        assert get_trace_id() == recorder.trace_id
        assert get_current_span_id() == recorder.root_span_id
    assert recorder.events[0].event == "trace.start"
    assert recorder.events[-1].event == "trace.end"
    # 退出后上下文被还原
    assert get_recorder() is None
    assert get_trace_id() is None
    assert get_current_span_id() is None


def test_span_parent_and_duration() -> None:
    recorder = TraceRecorder()
    with trace_scope(recorder):
        with span(recorder, "outer"):
            with span(recorder, "inner"):
                pass
    starts = [event for event in recorder.events if event.event == "span.start"]
    ends = [event for event in recorder.events if event.event == "span.end"]
    assert [event.payload["span"] for event in starts] == ["outer", "inner"]
    assert starts[0].parent_span_id == recorder.root_span_id
    assert starts[1].parent_span_id == starts[0].span_id
    assert all(event.payload["status"] == "ok" for event in ends)
    assert all(event.payload["duration_ms"] >= 0 for event in ends)


def test_span_records_error_and_reraises() -> None:
    recorder = TraceRecorder()
    with trace_scope(recorder):
        with pytest.raises(RuntimeError):
            with span(recorder, "boom"):
                raise RuntimeError("failed")
    end = [event for event in recorder.events if event.event == "span.end" and event.payload["span"] == "boom"][0]
    assert end.payload["status"] == "error"
    assert end.payload["error_type"] == "RuntimeError"


def test_span_without_recorder_returns_id() -> None:
    with span(None, "noop") as span_id:
        assert span_id


def test_recorder_redacts_payload() -> None:
    recorder = TraceRecorder()
    recorder.add("test", api_key="sk-abcdef123456")
    payload = recorder.events[0].payload
    assert payload["api_key"] != "sk-abcdef123456"


def test_recorder_ignores_events_after_close() -> None:
    recorder = TraceRecorder()
    recorder.add("before")
    recorder.close()
    after = recorder.add("after")
    assert after.event == "after"
    assert [event.event for event in recorder.events] == ["before"]


def test_trace_jsonl_roundtrip(tmp_path: Path) -> None:
    recorder = TraceRecorder()
    with trace_scope(recorder):
        recorder.add("custom", value=1)
    path = recorder.write_jsonl(tmp_path / "nested" / "trace.jsonl")
    loaded = read_trace(path)
    assert loaded[0]["event"] == "trace.start"
    assert loaded[-1]["event"] == "trace.end"
    assert any(item["event"] == "custom" for item in loaded)


def test_metrics_snapshot_and_reset() -> None:
    registry = MetricsRegistry()
    registry.incr("calls_total")
    registry.incr("calls_total", status="ok")
    registry.observe("latency_ms", 1.0)
    registry.observe("latency_ms", 2.0)
    registry.observe("latency_ms", 3.0)
    registry.observe("latency_ms", 4.0)
    snapshot = registry.snapshot()
    assert snapshot["counters"]["calls_total"] == 1.0
    assert snapshot["counters"]["calls_total{status=ok}"] == 1.0
    latency = snapshot["histograms"]["latency_ms"]
    assert latency["count"] == 4
    assert latency["avg"] == 2.5
    assert latency["p50"] == 2.5
    assert latency["p95"] == 3.85
    registry.reset()
    assert registry.snapshot() == {"counters": {}, "histograms": {}}


def test_percentile_single_and_global_reset() -> None:
    registry = MetricsRegistry()
    registry.observe("single", 7.0)
    assert registry.snapshot()["histograms"]["single"]["p95"] == 7.0
    get_metrics().incr("global")
    reset_metrics()
    assert get_metrics().snapshot() == {"counters": {}, "histograms": {}}


def test_ids_are_stable_length() -> None:
    assert len(new_trace_id()) == 12
    assert len(new_span_id()) == 8
