"""
结构化日志模块

每条日志包含：时间 | 级别 | 模块 | trace_id | 消息
"""
import logging
import sys
import uuid
from contextvars import ContextVar

trace_id_ctx: ContextVar[str] = ContextVar("trace_id", default="")


class TraceIdFilter(logging.Filter):
    """日志过滤器：自动注入 trace_id"""
    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = trace_id_ctx.get("")
        return True


def get_logger(name: str) -> logging.Logger:
    """创建并配置结构化 Logger"""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-5s | %(name)s | tid=%(trace_id)s | %(message)s",
        datefmt="%H:%M:%S"
    ))
    handler.addFilter(TraceIdFilter())
    logger.addHandler(handler)
    return logger


def new_trace_id() -> str:
    """生成新的 trace_id 并存入上下文"""
    tid = uuid.uuid4().hex[:8]
    trace_id_ctx.set(tid)
    return tid


logger = get_logger("mcp_demo")
