"""结构化日志。

与 ``telemetry`` 的分工：
- ``telemetry`` 面向机器：记录完整链路事件，用于事后回溯与门禁断言；
- ``logging_setup`` 面向人：输出关键节点，默认一行一条，便于终端排查。

安全设计：
1. 默认输出到 **stderr**。MCP 的 stdio 传输占用 stdout，任何 stdout 噪声都会破坏
   JSON-RPC 协议；即使当前项目使用 Streamable-HTTP，也保持这一约束。
2. 所有日志在格式化前经过 ``redact_text``，避免密钥被打印。
3. 日志自动携带 ``trace_id`` / ``span_id``，与 Trace 文件可交叉检索。
"""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, TextIO

from .redaction import redact_text
from .telemetry import get_current_span_id, get_trace_id

# 包级 logger 名称；业务模块统一挂在它下面，方便一次性配置
LOGGER_NAME = "mcp_demo"

# JSON 日志允许透出的自定义字段白名单。
# 采用白名单而不是 ``record.__dict__`` 全量输出，避免把第三方库的意外字段（可能含敏感信息）带出去。
_ALLOWED_EXTRA_FIELDS = (
    "event",
    "tool",
    "step",
    "status",
    "code",
    "severity",
    "duration_ms",
    "trace_id",
    "span_id",
)


class _TraceContextFilter(logging.Filter):
    """把当前 Trace 上下文注入日志记录。"""

    def filter(self, record: logging.LogRecord) -> bool:
        # 通过 __dict__ 动态附加字段：LogRecord 的类型存根不包含自定义属性，
        # 直接赋值会让 mypy 报 attr-defined；setattr 又会被 ruff B010 拦截。
        record.__dict__["trace_id"] = get_trace_id() or "-"
        record.__dict__["span_id"] = get_current_span_id() or "-"
        return True


class _SecretRedactionFilter(logging.Filter):
    """在格式化前对最终消息做凭据脱敏。

    通过 ``record.getMessage()`` 先完成 ``%s`` 参数渲染，再统一替换，
    这样无论是消息模板还是参数里带密钥都能覆盖。
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 - 日志链路不能因为格式化失败而中断业务
            return True
        redacted = redact_text(message)
        if redacted != message:
            # 清空 args，防止后续 Formatter 再次拼接出未脱敏内容
            record.msg = redacted
            record.args = ()
        return True


class TextFormatter(logging.Formatter):
    """面向终端的单行文本格式。"""

    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s | %(levelname)-5s | %(name)s | tid=%(trace_id)s sid=%(span_id)s | %(message)s",
            datefmt="%H:%M:%S",
        )


class JsonFormatter(logging.Formatter):
    """面向采集系统的 JSON Lines 格式。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": getattr(record, "trace_id", "-"),
            "span_id": getattr(record, "span_id", "-"),
        }
        for field in _ALLOWED_EXTRA_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    level: str | int = "INFO",
    fmt: str | None = None,
    stream: TextIO | None = None,
    force: bool = False,
) -> logging.Logger:
    """配置包级 logger。

    :param level: 日志级别（字符串或 logging 常量）
    :param fmt: ``text`` 或 ``json``；默认读环境变量 ``MCP_DEMO_LOG_FORMAT``
    :param stream: 输出流，默认 stderr
    :param force: 是否强制重建 handler（测试/热更新场景使用）
    """
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    # 避免日志向上冒泡到 root 造成重复输出；采集由本 logger 的 handler 负责
    logger.propagate = False
    if logger.handlers and not force:
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    resolved_fmt = (fmt or os.getenv("MCP_DEMO_LOG_FORMAT", "text")).strip().lower()
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter() if resolved_fmt == "json" else TextFormatter())
    # 先脱敏再注入上下文：两个 filter 都是纯函数，顺序不影响结果
    handler.addFilter(_SecretRedactionFilter())
    handler.addFilter(_TraceContextFilter())
    logger.addHandler(handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """获取带包前缀的子 logger。

    首次调用会完成默认配置，因此业务模块只需 ``get_logger(__name__)`` 即可。
    """
    configure_logging()
    suffix = name.rsplit(".", maxsplit=1)[-1]
    return logging.getLogger(f"{LOGGER_NAME}.{suffix}")
