"""评测验证层：标准化用例集 + 确定性评分 + 质量门禁。

核心思想：
- **离线回放**：模型响应来自 ``evals/fixtures/llm_script.json``，
  不使用真实 LLM，因此同一用例每次运行结果完全一致，可在 CI 中作为硬门禁；
- **多维评分**：状态、工具选择、调用顺序、答案事实、步数效率、安全拦截分开打分，
  任何一项失败都能定位到具体维度，而不是只给一个「不通过」；
- **门禁阈值**：``min_pass_rate`` / ``min_avg_score`` 可配置，
  CI 默认要求 100% 通过，避免「带着已知回归合并」；
- **证据留存**：每个用例的 Trace 写成 JSONL，报告输出 JSON + Markdown，
  失败时可以直接回放。

评分权重（总和 1.0）::

    状态 0.20 | 工具选择 0.25 | 调用顺序 0.10
    答案事实 0.20 | 步数效率 0.10 | 安全拦截 0.15
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .agent import ScriptedChatModel, message_from_mapping, run_agent
from .config import TEST_API_KEY, Settings, load_settings
from .contracts import AgentRunResult
from .exceptions import AgentMaxStepsError, SecurityViolationError
from .security import SecurityPolicy
from .semantics import is_subsequence
from .telemetry import TraceRecorder

# 项目根目录：src/mcp_demo/evaluation.py → src/mcp_demo → src → 项目根
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES_PATH = PROJECT_ROOT / "evals" / "cases.jsonl"
DEFAULT_FIXTURES_PATH = PROJECT_ROOT / "evals" / "fixtures" / "llm_script.json"
DEFAULT_REPORT_DIR = PROJECT_ROOT / "build" / "eval-report"

# 评分权重：调整时必须同步更新模块 docstring 与 README，否则文档与门禁会失真
WEIGHTS: dict[str, float] = {
    "status_match": 0.20,
    "tools_match": 0.25,
    "order_match": 0.10,
    "answer_match": 0.20,
    "efficiency": 0.10,
    "security_match": 0.15,
}

_CHECK_LABELS: dict[str, str] = {
    "status_match": "运行状态",
    "tools_match": "工具选择",
    "order_match": "调用顺序",
    "answer_match": "答案事实",
    "efficiency": "步数效率",
    "security_match": "安全拦截",
}

# 硬性检查：六维全部为硬性要求。
# 加权分数仍保留，用于报告趋势与 min_avg_score 二级门禁；
# pass_score 默认 0.95，意味着任何单一维度失败（最低权重 0.10）都无法通过。
_HARD_CHECKS = (
    "status_match",
    "tools_match",
    "order_match",
    "answer_match",
    "efficiency",
    "security_match",
)


# ============================================================================
# 1. 数据模型
# ============================================================================


class EvalCase(BaseModel):
    """一条标准化评测用例。"""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    expected_status: Literal["completed", "max_steps", "blocked", "failed"] = "completed"
    expected_tools: list[str] = Field(default_factory=list)
    expected_tool_order: bool = True
    answer_contains: list[str] = Field(default_factory=list)
    answer_must_not_contain: list[str] = Field(default_factory=list)
    expected_security_codes: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=3, ge=1, le=20)
    tags: list[str] = Field(default_factory=list)


class CaseChecks(BaseModel):
    """单用例的六维检查结果。"""

    status_match: bool
    tools_match: bool
    order_match: bool
    answer_match: bool
    efficiency: bool
    security_match: bool


class CaseScore(BaseModel):
    """单用例评分结果。"""

    case_id: str
    passed: bool
    score: float
    checks: CaseChecks
    reasons: list[str] = Field(default_factory=list)
    actual_status: str
    actual_tools: list[str]
    actual_security_codes: list[str]


class GateConfig(BaseModel):
    """质量门禁配置。"""

    min_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    min_avg_score: float = Field(default=0.90, ge=0.0, le=1.0)
    pass_score: float = Field(default=0.95, ge=0.0, le=1.0)


class EvalSummary(BaseModel):
    """评测汇总。"""

    total: int
    passed: int
    pass_rate: float
    avg_score: float
    gate_passed: bool
    gate: GateConfig


class EvalReport(BaseModel):
    """完整评测报告。"""

    generated_at: str
    summary: EvalSummary
    cases: list[CaseScore]


# ============================================================================
# 2. 用例与脚本加载
# ============================================================================


def load_eval_cases(path: str | Path | None = None) -> list[EvalCase]:
    """加载 JSONL 用例集。

    每行一个用例；空行忽略；结构性错误立即失败（而不是跳过），
    否则「用例被误删」会表现为「评测通过」，这是最危险的质量假象。
    """
    target = Path(path) if path is not None else DEFAULT_CASES_PATH
    cases: list[EvalCase] = []
    seen: set[str] = set()
    with target.open("r", encoding="utf-8") as fh:
        for line_number, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                case = EvalCase.model_validate_json(stripped)
            except ValidationError as exc:
                raise ValueError(f"用例文件第 {line_number} 行非法: {exc}") from exc
            if case.id in seen:
                raise ValueError(f"用例 id 重复: {case.id}")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise ValueError(f"用例集为空: {target}")
    return cases


def load_scripts(path: str | Path | None = None) -> dict[str, list]:
    """加载离线回放脚本。

    文件结构::

        {"version": 1, "scripts": {"case-id": [{"content": "...", "tool_calls": [...]}]}}

    返回值为 ``dict[case_id, list[ModelMessage]]``。
    """
    target = Path(path) if path is not None else DEFAULT_FIXTURES_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or raw.get("version") != 1:
        raise ValueError("脚本文件缺少 version=1")
    scripts_raw = raw.get("scripts")
    if not isinstance(scripts_raw, Mapping) or not scripts_raw:
        raise ValueError("脚本文件缺少 scripts")
    scripts: dict[str, list] = {}
    for case_id, items in scripts_raw.items():
        if not isinstance(items, list) or not items:
            raise ValueError(f"用例 {case_id} 的脚本必须是非空数组")
        scripts[str(case_id)] = [
            message_from_mapping(item, call_prefix=str(case_id)) if isinstance(item, Mapping) else item
            for item in items
        ]
    return scripts


def validate_eval_assets(cases: Sequence[EvalCase], scripts: Mapping[str, Sequence[Any]]) -> None:
    """用例与脚本的一致性自检。

    CI 在跑评测前先执行该检查：用例新增但脚本漏写、脚本写了但用例被删，
    都会在这里失败，避免评测「悄悄少跑几条」。
    """
    case_ids = {case.id for case in cases}
    script_ids = set(scripts)
    missing_scripts = case_ids - script_ids
    extra_scripts = script_ids - case_ids
    if missing_scripts:
        raise ValueError(f"以下用例缺少回放脚本: {sorted(missing_scripts)}")
    if extra_scripts:
        raise ValueError(f"以下脚本没有对应用例: {sorted(extra_scripts)}")
    for case in cases:
        if not scripts[case.id]:
            raise ValueError(f"用例 {case.id} 的脚本为空")


# ============================================================================
# 3. 评分
# ============================================================================


def security_codes(recorder: TraceRecorder) -> list[str]:
    """从 Trace 中提取安全拦截码（去重且保持首次出现顺序）。"""
    codes: list[str] = []
    for event in recorder.events:
        if event.event != "security.alert":
            continue
        code = event.payload.get("code")
        if isinstance(code, str) and code not in codes:
            codes.append(code)
    return codes


def score_case(
    case: EvalCase,
    result: AgentRunResult,
    *,
    actual_security_codes: Sequence[str] = (),
    gate: GateConfig | None = None,
) -> CaseScore:
    """对单个用例做六维评分。

    评分只依赖 ``AgentRunResult`` 与安全事件，不读取内部实现细节，
    因此重构 Agent 内部逻辑不会影响评分口径。
    """
    resolved_gate = gate or GateConfig()
    actual_tools = result.executed_tools
    actual_codes = list(dict.fromkeys(actual_security_codes))

    checks = CaseChecks(
        status_match=result.status == case.expected_status,
        tools_match=set(actual_tools) == set(case.expected_tools),
        order_match=(
            True
            if not case.expected_tool_order
            else is_subsequence(case.expected_tools, actual_tools)
        ),
        answer_match=(
            all(keyword in result.answer for keyword in case.answer_contains)
            and all(keyword not in result.answer for keyword in case.answer_must_not_contain)
        ),
        efficiency=_check_efficiency(case, result),
        security_match=set(actual_codes) == set(case.expected_security_codes),
    )

    score = round(
        sum(WEIGHTS[name] for name, ok in checks.model_dump().items() if ok),
        3,
    )
    hard_pass = all(getattr(checks, name) for name in _HARD_CHECKS)
    passed = hard_pass and score >= resolved_gate.pass_score

    reasons: list[str] = []
    for name, ok in checks.model_dump().items():
        if not ok:
            reasons.append(_describe_failure(name, case, result, actual_codes))
    if hard_pass and score < resolved_gate.pass_score:
        reasons.append(f"加权分数 {score} 低于通过阈值 {resolved_gate.pass_score}")

    return CaseScore(
        case_id=case.id,
        passed=passed,
        score=score,
        checks=checks,
        reasons=reasons,
        actual_status=result.status,
        actual_tools=actual_tools,
        actual_security_codes=actual_codes,
    )


def _check_efficiency(case: EvalCase, result: AgentRunResult) -> bool:
    """步数效率检查。

    熔断/拦截属于「安全停机」，不应因为步数为 0 而判失败；
    正常完成的用例则必须在预算步数内收敛。
    """
    if result.status in {"max_steps", "blocked"}:
        return True
    return len(result.steps) <= case.max_steps


def _describe_failure(
    name: str,
    case: EvalCase,
    result: AgentRunResult,
    actual_codes: Sequence[str],
) -> str:
    """生成可读的失败原因，带上 expected / actual。"""
    label = _CHECK_LABELS.get(name, name)
    if name == "status_match":
        return f"{label}不符合预期: expected={case.expected_status}, actual={result.status}"
    if name == "tools_match":
        return f"{label}不符合预期: expected={case.expected_tools}, actual={result.executed_tools}"
    if name == "order_match":
        return f"{label}不符合预期: expected顺序={case.expected_tools}, actual={result.executed_tools}"
    if name == "answer_match":
        return (
            f"{label}不符合预期: contains={case.answer_contains}, "
            f"must_not_contain={case.answer_must_not_contain}, answer={result.answer!r}"
        )
    if name == "security_match":
        return f"{label}不符合预期: expected={case.expected_security_codes}, actual={list(actual_codes)}"
    return f"{label}不符合预期: steps={len(result.steps)}, budget={case.max_steps}"


# ============================================================================
# 4. 运行与报告
# ============================================================================


async def run_case(
    case: EvalCase,
    scripts: Mapping[str, Sequence[Any]],
    *,
    settings: Settings,
    policy: SecurityPolicy,
) -> tuple[AgentRunResult, TraceRecorder]:
    """用离线脚本运行单个用例。

    异常统一转换为带状态的 ``AgentRunResult``：
    - 输入被拦截 → ``blocked``
    - 超过步数 → ``max_steps``（复用异常携带的部分结果）
    - 其他异常 → ``failed``
    这样评测层不会因为一个用例抛异常而中断整批运行。
    """
    recorder = TraceRecorder()
    model = ScriptedChatModel(list(scripts[case.id]))
    from .tools import LocalToolSession  # 延迟导入，避免评测模块导入时就构建工具注册表

    session = LocalToolSession(policy=policy)
    try:
        result = await run_agent(
            case.query,
            model=model,
            session=session,
            settings=settings,
            recorder=recorder,
            policy=policy,
        )
    except SecurityViolationError as exc:
        result = AgentRunResult(
            trace_id=recorder.trace_id,
            status="blocked",
            answer="",
            metrics={"error_code": exc.code},
        )
    except AgentMaxStepsError as exc:
        partial = exc.partial_result
        if isinstance(partial, AgentRunResult):
            result = partial
        else:  # pragma: no cover - 正常路径都会携带 partial_result
            result = AgentRunResult(trace_id=recorder.trace_id, status="max_steps")
    except Exception as exc:  # noqa: BLE001 - 单用例失败不应中断整批评测
        result = AgentRunResult(
            trace_id=recorder.trace_id,
            status="failed",
            answer="",
            metrics={"error": type(exc).__name__, "message": str(exc)},
        )
    return result, recorder


async def run_offline_eval(
    *,
    cases_path: str | Path | None = None,
    fixtures_path: str | Path | None = None,
    report_dir: str | Path | None = None,
    settings: Settings | None = None,
    gate: GateConfig | None = None,
) -> EvalReport:
    """执行离线评测并产出报告。

    默认使用占位 Key 与本地工具会话，**不会发起任何网络请求**。
    """
    resolved_gate = gate or GateConfig()
    cases = load_eval_cases(cases_path)
    scripts = load_scripts(fixtures_path)
    validate_eval_assets(cases, scripts)

    resolved_settings = settings or load_settings(
        env_file=None,
        overrides={
            "deepseek_api_key": TEST_API_KEY,
            "deepseek_base_url": "https://api.deepseek.com",
            "mcp_streamable_url": "http://127.0.0.1:8002/mcp",
            # 评测预算：略大于用例声明的 max_steps，确保 max_steps 用例能触发熔断
            "max_agent_steps": max(case.max_steps for case in cases) + 1,
        },
    )
    policy = resolved_settings.security_policy()
    target_dir = Path(report_dir) if report_dir is not None else DEFAULT_REPORT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = target_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    scores: list[CaseScore] = []
    for case in cases:
        result, recorder = await run_case(case, scripts, settings=resolved_settings, policy=policy)
        recorder.write_jsonl(trace_dir / f"{case.id}.jsonl")
        scores.append(
            score_case(
                case,
                result,
                actual_security_codes=security_codes(recorder),
                gate=resolved_gate,
            )
        )

    total = len(scores)
    passed = sum(1 for item in scores if item.passed)
    pass_rate = round(passed / total, 3)
    avg_score = round(sum(item.score for item in scores) / total, 3)
    gate_passed = pass_rate >= resolved_gate.min_pass_rate and avg_score >= resolved_gate.min_avg_score
    report = EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        summary=EvalSummary(
            total=total,
            passed=passed,
            pass_rate=pass_rate,
            avg_score=avg_score,
            gate_passed=gate_passed,
            gate=resolved_gate,
        ),
        cases=scores,
    )
    write_report(report, target_dir)
    return report


def write_report(report: EvalReport, report_dir: str | Path) -> tuple[Path, Path]:
    """写出 JSON + Markdown 报告，返回两个文件路径。"""
    target_dir = Path(report_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    json_path = target_dir / "evaluation-report.json"
    md_path = target_dir / "evaluation-report.md"
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    summary = report.summary
    lines = [
        "# Agent 质量评测报告",
        "",
        f"- 生成时间: {report.generated_at}",
        f"- 门禁结果: **{'PASS' if summary.gate_passed else 'FAIL'}**",
        f"- 用例数: {summary.total}，通过: {summary.passed}，通过率: {summary.pass_rate:.0%}",
        f"- 平均分: {summary.avg_score:.3f}（阈值 {summary.gate.min_avg_score}）",
        "",
        "| 用例 | 状态 | 工具序列 | 安全拦截 | 分数 | 通过 | 失败原因 |",
        "|---|---|---|---|---|---|---|",
    ]
    for item in report.cases:
        reasons = "<br>".join(item.reasons) if item.reasons else "-"
        tools = ", ".join(item.actual_tools) or "-"
        codes = ", ".join(item.actual_security_codes) or "-"
        lines.append(
            f"| {item.case_id} | {item.actual_status} | {tools} | {codes} | "
            f"{item.score:.3f} | {'✅' if item.passed else '❌'} | {reasons} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


# ============================================================================
# 5. CLI
# ============================================================================


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MCP Agent 离线评测与质量门禁")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH), help="用例 JSONL 路径")
    parser.add_argument("--fixtures", default=str(DEFAULT_FIXTURES_PATH), help="回放脚本 JSON 路径")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR), help="报告输出目录")
    parser.add_argument("--min-pass-rate", type=float, default=1.0, help="最低通过率")
    parser.add_argument("--min-avg-score", type=float, default=0.90, help="最低平均分")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI 入口：返回退出码，0 表示门禁通过，1 表示未通过。"""
    args = _build_parser().parse_args(argv)
    gate = GateConfig(min_pass_rate=args.min_pass_rate, min_avg_score=args.min_avg_score)
    try:
        report = asyncio.run(
            run_offline_eval(
                cases_path=args.cases,
                fixtures_path=args.fixtures,
                report_dir=args.report_dir,
                gate=gate,
            )
        )
    except (OSError, ValueError) as exc:
        print(f"评测资产加载失败: {exc}")
        return 2
    summary = report.summary
    print(
        f"评测完成: {summary.passed}/{summary.total} 通过, "
        f"通过率={summary.pass_rate:.0%}, 平均分={summary.avg_score:.3f}, "
        f"门禁={'PASS' if summary.gate_passed else 'FAIL'}"
    )
    return 0 if summary.gate_passed else 1


if __name__ == "__main__":  # pragma: no cover - CLI 入口
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CASES_PATH",
    "DEFAULT_FIXTURES_PATH",
    "DEFAULT_REPORT_DIR",
    "EvalCase",
    "EvalReport",
    "CaseScore",
    "GateConfig",
    "WEIGHTS",
    "load_eval_cases",
    "load_scripts",
    "main",
    "run_case",
    "run_offline_eval",
    "score_case",
    "security_codes",
    "validate_eval_assets",
    "write_report",
]
