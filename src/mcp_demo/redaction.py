"""敏感信息脱敏。

为什么单独成模块：
- 日志、Trace、评测报告、安全告警都会输出上下文，任何一处漏脱敏都可能泄露密钥；
- 统一在「数据进入可观测性管道之前」脱敏，而不是在每个调用点各自 ``replace``。

脱敏策略：
1. 键名命中 ``SENSITIVE_KEY_PATTERN`` 的字段，值替换为掩码；
2. 文本中的 ``sk-`` 密钥、``Bearer`` 令牌、``key=value`` 形式凭据统一替换；
3. 保持数据结构形状不变，方便下游 JSON 序列化与断言。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

# 掩码占位符：固定值便于测试断言与日志检索
MASK = "***"

# 键名敏感词：覆盖常见凭据命名，大小写不敏感
SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|access[_-]?key|access[_-]?token|auth|authorization|"
    r"secret|password|passwd|credential|cookie|session[_-]?id)",
    re.IGNORECASE,
)

# 文本中的凭据特征
_SK_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{6,}")
_BEARER_PATTERN = re.compile(r"(Bearer)\s+[A-Za-z0-9._\-]+", re.IGNORECASE)
_KV_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|token|secret|password)\s*[=:]\s*([^\s,;]+)"
)


def mask_secret(value: str) -> str:
    """把单个敏感值转成可读掩码。

    保留前 3 位与后 2 位，便于在日志里确认「是哪把钥匙」而不泄露完整值。
    长度不足 8 的值直接返回 ``***``，避免掩码本身泄露太多信息。
    """
    if not value or len(value) <= 8:
        return MASK
    return f"{value[:3]}{MASK}{value[-2:]}"


def redact_text(text: str) -> str:
    """对任意文本做凭据替换。

    该函数必须是幂等的：重复调用结果一致，避免日志多次格式化后掩码被二次破坏。
    """
    if not text:
        return text
    redacted = _SK_PATTERN.sub(f"sk-{MASK}", text)
    redacted = _BEARER_PATTERN.sub(rf"\1 {MASK}", redacted)
    redacted = _KV_PATTERN.sub(lambda m: f"{m.group(1)}={MASK}", redacted)
    return redacted


def redact_value(value: Any, *, key: str | None = None) -> Any:
    """按「键名 + 值类型」递归脱敏。

    - 命中敏感键名的字符串直接掩码；
    - 普通字符串做文本特征替换；
    - Mapping / list / tuple 递归处理，保持原有容器类型；
    - 其他标量原样返回。
    """
    if isinstance(value, str):
        if key is not None and SENSITIVE_KEY_PATTERN.search(key):
            # 已经是掩码时保持幂等
            return value if value == MASK else mask_secret(value)
        return redact_text(value)
    if isinstance(value, Mapping):
        return redact_mapping(value)
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


def redact_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """递归脱敏一个字典，返回新字典（不修改调用方数据）。"""
    result: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = str(raw_key)
        result[key] = redact_value(value, key=key)
    return result
