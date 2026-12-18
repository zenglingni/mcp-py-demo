"""单元测试层：结构化日志。"""

from __future__ import annotations

import io
import json
import logging

from mcp_demo.logging_setup import LOGGER_NAME, configure_logging, get_logger


def test_json_formatter_includes_event_and_context() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", fmt="json", stream=stream, force=True)
    logger = get_logger("tests")
    logger.info("hello", extra={"event": "unit.test", "status": "ok"})
    payload = json.loads(stream.getvalue().strip())
    assert payload["message"] == "hello"
    assert payload["event"] == "unit.test"
    assert payload["status"] == "ok"
    # 未开启 trace 时使用占位符，保证字段结构稳定
    assert payload["trace_id"] == "-"
    assert payload["span_id"] == "-"


def test_text_formatter_and_trace_fields() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", fmt="text", stream=stream, force=True)
    logger = get_logger("tests")
    logger.warning("warn message")
    output = stream.getvalue()
    assert "warn message" in output
    assert "tid=-" in output
    assert "sid=-" in output


def test_secret_is_redacted_in_log() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", fmt="json", stream=stream, force=True)
    logger = get_logger("tests")
    key = "sk-abcdef1234567890"
    logger.info("api_key=%s", key)
    output = stream.getvalue()
    assert key not in output
    # key=value 形式会被 KV 规则整体掩码为 api_key=***
    assert "***" in output


def test_json_formatter_records_exception() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO", fmt="json", stream=stream, force=True)
    logger = get_logger("tests")
    try:
        raise ValueError("boom")
    except ValueError:
        logger.exception("failed")
    payload = json.loads(stream.getvalue().strip())
    assert "ValueError: boom" in payload["exception"]


def test_configure_is_idempotent_and_force_rebuilds() -> None:
    stream = io.StringIO()
    logger = configure_logging(level="INFO", fmt="text", stream=stream)
    first_handler = logger.handlers[0]
    configure_logging(level="DEBUG", fmt="text", stream=stream)
    assert logger.handlers[0] is first_handler
    configure_logging(level="INFO", fmt="json", stream=stream, force=True)
    assert len(logger.handlers) == 1
    assert logger.handlers[0] is not first_handler
    assert logger.propagate is False


def test_get_logger_prefix() -> None:
    logger = get_logger("mcp_demo.agent")
    assert logger.name == f"{LOGGER_NAME}.agent"
    assert isinstance(logger, logging.Logger)
