"""可观测性基础设施：Trace + Metrics。

设计目标：
1. **全链路可回溯**：一次 Agent 运行对应一个 ``trace_id``，内部每个阶段一个 ``span``，
   事件以 ``trace.start → span.start → ... → span.end → trace.end`` 顺序落盘；
2. **父子上文可归因**：每个 span 记录 ``parent_span_id``，可以还原调用树；
3. **零外部依赖**：不绑定 OpenTelemetry / Jaeger，结构化 JSONL 即可被任意后端消费；
4. **默认安全**：所有写入 Trace 的 payload 先经过脱敏，避免密钥进入观测数据。

并发安全说明：
- 使用 :class:`contextvars.ContextVar` 保存当前 trace / span，天然支持 asyncio 任务隔离；
- 同一 trace 内的事件列表由单事件循环写入，无需额外加锁；跨线程场景请为每个线程创建独立 recorder。
"""

from __future__ import annotations

import json
import math
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .redaction import redact_mapping

# ============================================================================
# 1. 基础 ID 与时间
# ============================================================================


def new_trace_id() -> str:
    """生成 12 位十六进制 trace_id。

    长度权衡：8 位在日志量很大时存在碰撞概率，16 位又太占空间，
    12 位（48 bit）对本项目的单机调试与 CI 报告足够。
    """
    return uuid.uuid4().hex[:12]


def new_span_id() -> str:
    """生成 8 位十六进制 span_id。"""
    return uuid.uuid4().hex[:8]


def _now_iso() -> str:
    """UTC ISO-8601 时间戳，保证跨机器、跨时区可排序。"""
    return datetime.now(UTC).isoformat()


# ============================================================================
# 2. 事件与 TraceRecorder
# ============================================================================


@dataclass(frozen=True)
class TraceEvent:
    """一条结构化 Trace 事件。

    字段固定，便于 JSONL 落盘、CI 断言与后端入库：
    - ``seq``：单调递增序号，用于还原严格时序；
    - ``span_id`` / ``parent_span_id``：调用树定位；
    - ``event``：事件名（如 ``llm.response``、``tool.call``）；
    - ``payload``：事件负载（已脱敏）。
    """

    seq: int
    timestamp: str
    trace_id: str
    span_id: str | None
    parent_span_id: str | None
    event: str
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """转换为可直接 JSON 序列化的字典。"""
        return {
            "seq": self.seq,
            "ts": self.timestamp,
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "event": self.event,
            "payload": self.payload,
        }


# 当前上下文中的 recorder / span。默认 None，表示「未开启追踪」，
# 此时记录函数退化为 no-op，业务代码无需到处判空。
_current_recorder: ContextVar[TraceRecorder | None] = ContextVar("mcp_demo_recorder", default=None)
_current_span_id: ContextVar[str | None] = ContextVar("mcp_demo_span_id", default=None)


class TraceRecorder:
    """单次链路的 Trace 收集器。

    使用方式::

        recorder = TraceRecorder()
        with trace_scope(recorder):
            with span(recorder, "agent.run"):
                recorder.add("llm.response", tool_calls=1)
        recorder.write_jsonl("trace.jsonl")
    """

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or new_trace_id()
        # 根 span 代表整条链路，所有顶层 span 都以它为 parent
        self.root_span_id = new_span_id()
        self._events: list[TraceEvent] = []
        self._closed = False

    @property
    def events(self) -> tuple[TraceEvent, ...]:
        """返回只读事件快照，防止调用方意外修改内部列表。"""
        return tuple(self._events)

    def add(
        self,
        event: str,
        *,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        **payload: Any,
    ) -> TraceEvent:
        """追加一条事件。

        span_id 未显式传入时自动取当前上下文 span，保证业务代码只关心事件内容。
        payload 在写入前统一脱敏，避免密钥/Token 进入 Trace 文件。
        """
        if self._closed:
            # 关闭后继续写入属于调用方 bug，直接丢弃并保持链路完整（不抛异常影响主流程）
            return TraceEvent(
                seq=len(self._events),
                timestamp=_now_iso(),
                trace_id=self.trace_id,
                span_id=span_id,
                parent_span_id=parent_span_id,
                event=event,
                payload=redact_mapping(payload),
            )
        resolved_span = span_id if span_id is not None else _current_span_id.get()
        record = TraceEvent(
            seq=len(self._events),
            timestamp=_now_iso(),
            trace_id=self.trace_id,
            span_id=resolved_span,
            parent_span_id=parent_span_id,
            event=event,
            payload=redact_mapping(payload),
        )
        self._events.append(record)
        return record

    def close(self) -> None:
        """标记链路关闭；之后的事件不再写入，避免 Trace 末尾出现「幽灵事件」。"""
        self._closed = True

    def to_dicts(self) -> list[dict[str, Any]]:
        """批量转换为字典。"""
        return [event.to_dict() for event in self._events]

    def write_jsonl(self, path: str | Path) -> Path:
        """把 Trace 写成 JSONL 文件，供 CI 归档与事后回放。

        使用 ``ensure_ascii=False`` 保留中文，方便人工排查。
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for event in self._events:
                fh.write(json.dumps(event.to_dict(), ensure_ascii=False) + "\n")
        return target


def get_recorder() -> TraceRecorder | None:
    """获取当前上下文中的 recorder（可能为 None）。"""
    return _current_recorder.get()


def get_trace_id() -> str | None:
    """获取当前 trace_id，供日志格式化器使用。"""
    recorder = _current_recorder.get()
    return recorder.trace_id if recorder is not None else None


def get_current_span_id() -> str | None:
    """获取当前 span_id，供日志格式化器使用。"""
    return _current_span_id.get()


@contextmanager
def trace_scope(recorder: TraceRecorder | None = None) -> Iterator[TraceRecorder]:
    """开启一次链路追踪。

    - 设置 ContextVar，使内部任意深度的 ``recorder.add`` / ``span`` 自动归属本链路；
    - 记录 ``trace.start`` / ``trace.end`` 作为链路边界，便于断言「链路完整」；
    - 退出时恢复 ContextVar，嵌套调用不会串链路。
    """
    rec = recorder or TraceRecorder()
    recorder_token = _current_recorder.set(rec)
    span_token = _current_span_id.set(rec.root_span_id)
    rec.add(
        "trace.start",
        span_id=rec.root_span_id,
        parent_span_id=None,
        trace_id=rec.trace_id,
    )
    try:
        yield rec
    finally:
        rec.add(
            "trace.end",
            span_id=rec.root_span_id,
            parent_span_id=None,
            trace_id=rec.trace_id,
        )
        rec.close()
        _current_span_id.reset(span_token)
        _current_recorder.reset(recorder_token)


@contextmanager
def span(recorder: TraceRecorder | None, name: str, **attributes: Any) -> Iterator[str]:
    """开启一个 span，自动记录开始/结束、耗时与异常状态。

    即使传入 ``recorder`` 为 None 也返回一个合法 span_id，
    这样业务代码可以无脑使用而不需要判空。
    """
    rec = recorder or _current_recorder.get()
    parent_span_id = _current_span_id.get()
    span_id = new_span_id()
    started = time.perf_counter()
    if rec is not None:
        rec.add(
            "span.start",
            span_id=span_id,
            parent_span_id=parent_span_id,
            span=name,
            attributes=attributes,
        )
    token = _current_span_id.set(span_id)
    try:
        yield span_id
    except Exception as exc:  # noqa: BLE001 - 需要记录任意异常后再原样抛出
        if rec is not None:
            rec.add(
                "span.end",
                span_id=span_id,
                parent_span_id=parent_span_id,
                span=name,
                status="error",
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
                error_type=type(exc).__name__,
                error=str(exc),
            )
        raise
    else:
        if rec is not None:
            rec.add(
                "span.end",
                span_id=span_id,
                parent_span_id=parent_span_id,
                span=name,
                status="ok",
                duration_ms=round((time.perf_counter() - started) * 1000, 3),
            )
    finally:
        _current_span_id.reset(token)


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """读取 JSONL Trace，供测试与离线分析复用。"""
    events: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


# ============================================================================
# 3. 指标埋点
# ============================================================================


def _metric_key(name: str, labels: dict[str, Any] | None) -> str:
    """把指标名与标签拼成稳定 key，例如 ``tool_calls_total{tool=add}``。"""
    if not labels:
        return name
    parts = ",".join(f"{key}={labels[key]}" for key in sorted(labels))
    return f"{name}{{{parts}}}"


def _percentile(values: list[float], ratio: float) -> float:
    """线性插值分位数，空样本返回 0.0。

    不引入 numpy：项目定位是轻量评测工具，保持依赖最小。
    """
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * ratio
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


class MetricsRegistry:
    """极简指标注册表：Counter + Histogram。

    设计取舍：
    - 不引入 prometheus_client，避免为 Demo 级别项目增加运行时依赖；
    - 快照输出 ``count / sum / min / max / avg / p50 / p95``，
      足以支撑「平均步数、工具调用次数、延迟」等门禁指标。
    """

    def __init__(self) -> None:
        # 使用普通 dict 而不是 defaultdict：显式取默认值可以让类型保持精确，
        # 也避免 mypy 对 defaultdict 泛型推断产生噪声。
        self._counters: dict[str, float] = {}
        self._histograms: dict[str, list[float]] = {}

    def incr(self, name: str, value: float = 1.0, **labels: Any) -> None:
        """计数器自增，支持标签维度。"""
        key = _metric_key(name, labels)
        self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, **labels: Any) -> None:
        """记录一次直方图样本（如耗时、步数）。"""
        key = _metric_key(name, labels)
        self._histograms.setdefault(key, []).append(float(value))

    def snapshot(self) -> dict[str, Any]:
        """导出可 JSON 序列化的指标快照。"""
        histograms: dict[str, Any] = {}
        for key, values in self._histograms.items():
            total = sum(values)
            histograms[key] = {
                "count": len(values),
                "sum": round(total, 3),
                "min": round(min(values), 3),
                "max": round(max(values), 3),
                "avg": round(total / len(values), 3),
                "p50": round(_percentile(values, 0.50), 3),
                "p95": round(_percentile(values, 0.95), 3),
            }
        return {
            "counters": {key: round(value, 3) for key, value in self._counters.items()},
            "histograms": histograms,
        }

    def reset(self) -> None:
        """清空所有指标，测试用例之间必须隔离。"""
        self._counters.clear()
        self._histograms.clear()


# 进程级单例：一次运行内共享，避免每个模块各自维护一份指标
_METRICS = MetricsRegistry()


def get_metrics() -> MetricsRegistry:
    """获取全局指标注册表。"""
    return _METRICS


def reset_metrics() -> None:
    """重置全局指标，测试 fixture 使用。"""
    _METRICS.reset()
