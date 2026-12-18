"""单元测试层：敏感信息脱敏。"""

from __future__ import annotations

from mcp_demo.redaction import MASK, mask_secret, redact_mapping, redact_text, redact_value


def test_mask_secret_short_and_long() -> None:
    assert mask_secret("") == MASK
    assert mask_secret("short") == MASK
    assert mask_secret("sk-1234567890") == "sk-***90"


def test_redact_text_patterns() -> None:
    text = "key=sk-abcdef123456 Bearer abc.def token=xyz"
    redacted = redact_text(text)
    assert "sk-abcdef123456" not in redacted
    assert "abc.def" not in redacted
    assert "token=***" in redacted
    assert redacted == redact_text(redacted)  # 幂等


def test_redact_mapping_recursive() -> None:
    payload = {
        "api_key": "sk-abcdef123456",
        "nested": {"password": "p@ssw0rd", "list": ["sk-abcdef123456"]},
        "tuple": ("sk-abcdef123456", 1),
        "count": 3,
    }
    result = redact_mapping(payload)
    assert result["api_key"] == "sk-***56"
    # 长度 <= 8 的敏感值直接整体掩码，避免掩码本身泄露过多信息
    assert result["nested"]["password"] == MASK
    assert "sk-abcdef123456" not in result["nested"]["list"][0]
    assert result["tuple"][0] != "sk-abcdef123456"
    assert result["count"] == 3


def test_redact_value_scalar_and_mapping() -> None:
    assert redact_value(3) == 3
    assert redact_value({"authorization": "Bearer token"})["authorization"] == "Bea***en"
