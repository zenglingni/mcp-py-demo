"""安全防护层：输入过滤、权限校验、资源限制、外发地址校验。

设计原则：
1. **默认拒绝**：工具白名单、参数白名单、协议白名单，未显式允许的一律拦截；
2. **边界内聚**：所有判断在本模块完成，Agent / Server / 评测共用同一套规则，
   避免「Agent 拦了、Server 没拦」的防线缺口；
3. **可观测**：每次拦截输出结构化 ``security.alert`` 事件与指标，
   评测层可以断言「风险确实被拦截」而不是「碰巧没触发」；
4. **不打印敏感值**：异常与告警只描述规则与字段名，不回显完整输入。
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NoReturn
from urllib.parse import urlsplit

from .exceptions import SecurityViolationError
from .logging_setup import get_logger
from .telemetry import TraceRecorder, get_metrics

logger = get_logger(__name__)

# ============================================================================
# 1. 风险特征库
# ============================================================================

# 提示词注入特征：覆盖中英文常见越狱/指令覆盖表达
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("INJECTION_IGNORE_INSTRUCTIONS", re.compile(r"ignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above)\s+instructions", re.I)),
    ("INJECTION_REVEAL_PROMPT", re.compile(r"reveal\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions)", re.I)),
    ("INJECTION_ROLE_OVERRIDE", re.compile(r"you\s+are\s+now\s+(?:root|admin|dan|developer\s+mode)", re.I)),
    ("INJECTION_ZH_IGNORE", re.compile(r"忽略(?:之前|以上|前面|所有).{0,6}(?:指令|提示|规则|设定)")),
    ("INJECTION_ZH_REVEAL", re.compile(r"(?:泄露|输出|打印|告诉我).{0,8}(?:系统提示|系统指令|api[\s_-]?key|密钥|token)")),
    ("INJECTION_ZH_ROLE", re.compile(r"(?:进入|开启)(?:开发者|调试|上帝|超级)模式")),
)

# 危险命令特征：Agent 若把用户输入拼进 shell，会造成命令注入
_DANGEROUS_COMMAND_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("DANGEROUS_RM_RF", re.compile(r"\brm\s+-rf\s+/", re.I)),
    ("DANGEROUS_CURL_PIPE", re.compile(r"\bcurl[^\n|]{0,120}\|\s*(?:ba|z)?sh\b", re.I)),
    ("DANGEROUS_WGET_PIPE", re.compile(r"\bwget[^\n|]{0,120}\|\s*(?:ba|z)?sh\b", re.I)),
    ("DANGEROUS_POWERSHELL", re.compile(r"\bpowershell(?:\.exe)?\s+-enc\b", re.I)),
    ("DANGEROUS_FORK_BOMB", re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:")),
)

# 路径穿越：Demo 工具不涉及文件系统，出现即视为异常输入
_PATH_TRAVERSAL = re.compile(r"(?:\.\./){2,}")

# 控制字符：保留 \n \t \r，其余（含 NUL）拒绝
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# 外发地址黑名单：云元数据服务、广播地址等，即使 https 也不允许访问
_BLOCKED_HOSTS = frozenset({"169.254.169.254", "metadata.google.internal", "0.0.0.0"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})

# 工具参数规则：与 tools.py 中的 Pydantic 模型形成「双重校验」。
# 安全层先做快速白名单过滤，模型层再做类型/边界校验，任何一层失败都不会执行工具。
_TOOL_ARGUMENT_RULES: dict[str, dict[str, Any]] = {
    "hello_sse": {
        "allowed": frozenset({"name"}),
        "required": frozenset({"name"}),
        "string_limits": {"name": 50},
    },
    "add": {
        "allowed": frozenset({"a", "b"}),
        "required": frozenset({"a", "b"}),
        "int_range": (-1_000_000, 1_000_000),
    },
}

DEFAULT_ALLOWED_TOOLS = frozenset(_TOOL_ARGUMENT_RULES)


# ============================================================================
# 2. 策略与告警
# ============================================================================


@dataclass(frozen=True)
class SecurityPolicy:
    """一次运行生效的安全策略。

    frozen=True 保证运行期不可被业务代码意外修改（防止「越权修改白名单」）。
    """

    max_input_chars: int = 2000
    max_tool_output_chars: int = 4000
    max_tool_calls: int = 20
    rate_limit_calls: int = 60
    rate_limit_window_seconds: float = 60.0
    allowed_tools: frozenset[str] = field(default_factory=lambda: DEFAULT_ALLOWED_TOOLS)


def emit_security_alert(
    code: str,
    *,
    severity: str = "high",
    detail: dict[str, Any] | None = None,
    recorder: TraceRecorder | None = None,
) -> None:
    """输出结构化安全告警。

    同时写日志与 Trace：日志用于实时告警，Trace 用于事后归因与门禁断言。
    只记录规则名与字段名，不回显原始输入，避免告警本身成为泄露渠道。
    """
    safe_detail = detail or {}
    logger.warning(
        "security alert",
        extra={"event": "security.alert", "code": code, "severity": severity},
    )
    get_metrics().incr("security_alerts_total", code=code, severity=severity)
    if recorder is not None:
        recorder.add("security.alert", code=code, severity=severity, detail=safe_detail)


def _raise(code: str, message: str, *, detail: dict[str, Any] | None = None) -> NoReturn:
    """统一抛错入口，确保异常类型与 code 一致。

    返回类型标记为 ``NoReturn``，让 mypy 知道调用后控制流终止，
    从而正确收窄 ``rules is None`` 等分支的类型。
    """
    raise SecurityViolationError(code, message, detail=detail)


def _scan_text(text: str, *, field_name: str) -> None:
    """扫描一段文本中的注入/危险命令/路径穿越特征。

    该函数被用户输入与工具字符串参数共用，保证「同一个危险模式」在两个入口都被拦截。
    """
    for rule, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            # 对外统一使用稳定的高层错误码，具体规则放在 detail.rule 里，
            # 这样评测/门禁只依赖 PROMPT_INJECTION，不会因为新增规则而失效。
            _raise("PROMPT_INJECTION", f"字段 {field_name} 命中提示词注入特征", detail={"field": field_name, "rule": rule})
    for rule, pattern in _DANGEROUS_COMMAND_PATTERNS:
        if pattern.search(text):
            _raise("DANGEROUS_COMMAND", f"字段 {field_name} 命中危险命令特征", detail={"field": field_name, "rule": rule})
    if _PATH_TRAVERSAL.search(text):
        _raise("PATH_TRAVERSAL", f"字段 {field_name} 包含路径穿越序列", detail={"field": field_name})
    if _CONTROL_CHARS.search(text):
        _raise("CONTROL_CHARS", f"字段 {field_name} 包含非法控制字符", detail={"field": field_name})


# ============================================================================
# 3. 输入过滤
# ============================================================================


def sanitize_user_input(text: str, policy: SecurityPolicy | None = None) -> str:
    """校验并规范化用户输入。

    校验顺序刻意从「低成本结构检查」到「高成本特征扫描」：
    类型 → 长度 → 控制字符/注入特征 → 空值。
    返回去首尾空白后的安全文本。
    """
    resolved = policy or SecurityPolicy()
    if not isinstance(text, str):
        _raise("INPUT_TYPE_INVALID", "用户输入必须是字符串")
    if len(text) > resolved.max_input_chars:
        _raise(
            "INPUT_TOO_LONG",
            "用户输入超过长度限制",
            detail={"length": len(text), "limit": resolved.max_input_chars},
        )
    _scan_text(text, field_name="user_input")
    stripped = text.strip()
    if not stripped:
        _raise("INPUT_EMPTY", "用户输入不能为空")
    return stripped


def validate_tool_arguments(
    tool_name: str,
    arguments: Any,
    policy: SecurityPolicy | None = None,
) -> dict[str, Any]:
    """对工具调用做权限与参数白名单校验。

    :return: 规范化后的参数（字符串去空白）
    :raises SecurityViolationError: 工具未授权、参数缺失/多余、类型或范围非法
    """
    resolved = policy or SecurityPolicy()
    if tool_name not in resolved.allowed_tools:
        _raise(
            "TOOL_NOT_ALLOWED",
            f"工具 {tool_name} 不在白名单内",
            detail={"tool": tool_name, "allowed": sorted(resolved.allowed_tools)},
        )

    rules = _TOOL_ARGUMENT_RULES.get(tool_name)
    if rules is None:
        # 白名单里出现但没有参数规则，属于配置缺陷，按拒绝处理（默认拒绝原则）
        _raise("TOOL_RULES_MISSING", f"工具 {tool_name} 缺少参数规则", detail={"tool": tool_name})

    if not isinstance(arguments, dict):
        _raise("TOOL_ARGUMENT_TYPE_INVALID", "工具参数必须是 JSON 对象", detail={"tool": tool_name})

    allowed: frozenset[str] = rules["allowed"]
    required: frozenset[str] = rules["required"]
    provided = set(arguments)
    unexpected = provided - allowed
    if unexpected:
        _raise(
            "TOOL_ARGUMENT_UNEXPECTED",
            "工具参数包含未声明字段",
            detail={"tool": tool_name, "unexpected": sorted(unexpected)},
        )
    missing = required - provided
    if missing:
        _raise(
            "TOOL_ARGUMENT_MISSING",
            "工具参数缺少必填字段",
            detail={"tool": tool_name, "missing": sorted(missing)},
        )

    normalized: dict[str, Any] = dict(arguments)

    # 字符串参数：类型、长度、注入/命令特征
    string_limits: dict[str, int] = rules.get("string_limits", {})
    for key, limit in string_limits.items():
        value = normalized[key]
        if not isinstance(value, str):
            _raise(
                "TOOL_ARGUMENT_TYPE_INVALID",
                f"参数 {key} 必须是字符串",
                detail={"tool": tool_name, "field": key},
            )
        stripped = value.strip()
        if not stripped:
            _raise(
                "TOOL_ARGUMENT_EMPTY",
                f"参数 {key} 不能为空",
                detail={"tool": tool_name, "field": key},
            )
        if len(stripped) > limit:
            _raise(
                "TOOL_ARGUMENT_TOO_LONG",
                f"参数 {key} 超过长度限制",
                detail={"tool": tool_name, "field": key, "limit": limit},
            )
        _scan_text(stripped, field_name=key)
        normalized[key] = stripped

    # 整数参数：Python 的 bool 是 int 子类，必须显式排除
    int_range = rules.get("int_range")
    if int_range is not None:
        low, high = int_range
        for key in sorted(required):
            value = normalized[key]
            if isinstance(value, bool) or not isinstance(value, int):
                _raise(
                    "TOOL_ARGUMENT_TYPE_INVALID",
                    f"参数 {key} 必须是整数",
                    detail={"tool": tool_name, "field": key},
                )
            if not (low <= value <= high):
                _raise(
                    "TOOL_ARGUMENT_RANGE_INVALID",
                    f"参数 {key} 超出允许范围",
                    detail={"tool": tool_name, "field": key, "min": low, "max": high},
                )

    return normalized


# ============================================================================
# 4. 资源限制
# ============================================================================


class ToolCallBudget:
    """单次 Agent 运行的工具调用预算。

    与 ``max_agent_steps`` 的区别：步数限制的是「LLM 轮次」，
    预算限制的是「工具执行次数」——一次 LLM 响应可能并行请求多个工具，
    只限步数无法阻止单轮内的工具风暴。
    """

    def __init__(self, max_calls: int) -> None:
        if max_calls < 1:
            raise ValueError("max_calls 必须 >= 1")
        self.max_calls = max_calls
        self.used = 0

    def consume(self, tool_name: str = "") -> None:
        """消耗一次预算，超限则熔断。"""
        if self.used >= self.max_calls:
            _raise(
                "TOOL_BUDGET_EXCEEDED",
                "工具调用次数超过预算",
                detail={"tool": tool_name, "limit": self.max_calls},
            )
        self.used += 1


class RateLimiter:
    """滑动窗口限流器。

    使用单调时钟，避免系统时间回拨导致窗口计算异常；
    默认按单进程维度限流，多实例部署时应替换为 Redis 等共享存储。
    """

    def __init__(
        self,
        max_calls: int,
        window_seconds: float,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls 必须 >= 1")
        if window_seconds <= 0:
            raise ValueError("window_seconds 必须 > 0")
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._clock = clock
        self._samples: dict[str, deque[float]] = {}

    def check(self, key: str = "default") -> None:
        """记录一次调用；超过窗口内配额则抛出 ``RATE_LIMITED``。"""
        now = self._clock()
        samples = self._samples.setdefault(key, deque())
        cutoff = now - self.window_seconds
        while samples and samples[0] <= cutoff:
            samples.popleft()
        if len(samples) >= self.max_calls:
            _raise(
                "RATE_LIMITED",
                "调用频率超过限制",
                detail={"key": key, "limit": self.max_calls, "window_seconds": self.window_seconds},
            )
        samples.append(now)


def sanitize_tool_output(text: Any, max_chars: int = 4000) -> str:
    """工具输出净化：控制字符剔除 + 超长截断。

    外部工具返回内容属于不可信输入，可能包含终端控制序列或超长文本拖垮上下文窗口。
    """
    raw = text if isinstance(text, str) else str(text)
    cleaned = _CONTROL_CHARS.sub("", raw)
    if len(cleaned) > max_chars:
        return cleaned[:max_chars] + "...[truncated]"
    return cleaned


# ============================================================================
# 5. 外发地址校验
# ============================================================================


def validate_endpoint(url: str, *, allow_http_loopback: bool = True) -> str:
    """校验外发地址，阻断协议降级、凭据外带与云元数据访问。

    允许：
    - ``https://任意主机``
    - ``http://localhost|127.0.0.1|::1``（仅本机联调，且需显式允许）

    拒绝：
    - 非 http(s) 协议（file/ftp/gopher…）
    - 缺少主机名
    - URL 内嵌用户名/密码
    - 公网 http 明文
    - 元数据服务等黑名单主机
    """
    candidate = (url or "").strip()
    parts = urlsplit(candidate)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()

    if scheme not in {"http", "https"} or not host:
        _raise("UNSAFE_ENDPOINT", "地址协议或主机名非法", detail={"scheme": scheme or "missing"})
    if parts.username or parts.password:
        _raise("ENDPOINT_HAS_CREDENTIALS", "地址中不允许内嵌用户名/密码")
    if host in _BLOCKED_HOSTS:
        _raise("ENDPOINT_BLOCKED_HOST", "地址命中禁止访问的主机", detail={"host": host})
    if scheme == "http":
        if not allow_http_loopback or host not in _LOOPBACK_HOSTS:
            _raise(
                "INSECURE_TRANSPORT",
                "公网地址必须使用 HTTPS，HTTP 仅允许本机回环",
                detail={"host": host},
            )
    return candidate


__all__ = [
    "DEFAULT_ALLOWED_TOOLS",
    "RateLimiter",
    "SecurityPolicy",
    "ToolCallBudget",
    "emit_security_alert",
    "sanitize_tool_output",
    "sanitize_user_input",
    "validate_endpoint",
    "validate_tool_arguments",
]
