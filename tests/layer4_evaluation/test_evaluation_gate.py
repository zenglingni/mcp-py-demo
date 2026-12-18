"""评测验证层：评分、用例资产自检与 CI 门禁。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mcp_demo.contracts import AgentRunResult, AgentStepRecord, ToolCallRecord
from mcp_demo.evaluation import (
    DEFAULT_CASES_PATH,
    DEFAULT_FIXTURES_PATH,
    CaseScore,
    EvalCase,
    EvalReport,
    EvalSummary,
    GateConfig,
    load_eval_cases,
    load_scripts,
    main,
    run_offline_eval,
    score_case,
    security_codes,
    validate_eval_assets,
    write_report,
)
from mcp_demo.telemetry import TraceRecorder


def _case(**overrides) -> EvalCase:
    data = {
        "id": "case-1",
        "query": "计算 1 + 2",
        "expected_tools": ["add"],
        "answer_contains": ["3"],
        "max_steps": 2,
    }
    data.update(overrides)
    return EvalCase(**data)


def _result(
    tools: list[str],
    answer: str,
    *,
    status: str = "completed",
    steps: int | None = None,
) -> AgentRunResult:
    calls = [
        ToolCallRecord(index=index + 1, step=1, name=name, arguments={}, ok=True, result_preview="ok")
        for index, name in enumerate(tools)
    ]
    step_count = steps if steps is not None else (len(tools) + 1 if tools else 1)
    step_records = [AgentStepRecord(index=index + 1, status="tool_calls" if index < step_count - 1 else "final") for index in range(step_count)]
    return AgentRunResult(
        trace_id="t",
        status=status,  # type: ignore[arg-type]
        answer=answer,
        steps=step_records,
        tool_calls=calls,
    )


def test_load_default_assets(project_root: Path) -> None:
    cases = load_eval_cases(project_root / "evals" / "cases.jsonl")
    scripts = load_scripts(project_root / "evals" / "fixtures" / "llm_script.json")
    assert len(cases) == 7
    assert len({case.id for case in cases}) == 7
    validate_eval_assets(cases, scripts)


def test_load_cases_rejects_bad_lines(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text('{"id":"x"}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_cases(invalid)

    duplicated = tmp_path / "dup.jsonl"
    line = '{"id":"x","query":"q"}'
    duplicated.write_text(f"{line}\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        load_eval_cases(duplicated)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="为空"):
        load_eval_cases(empty)


def test_load_scripts_rejects_bad_files(tmp_path: Path) -> None:
    for payload in [
        {"version": 2, "scripts": {}},
        {"version": 1},
        {"version": 1, "scripts": {"x": []}},
    ]:
        path = tmp_path / f"bad-{abs(hash(str(payload)))}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_scripts(path)


def test_validate_assets_missing_and_extra() -> None:
    cases = [_case(id="a")]
    with pytest.raises(ValueError, match="缺少回放脚本"):
        validate_eval_assets(cases, {})
    with pytest.raises(ValueError, match="没有对应用例"):
        validate_eval_assets(cases, {"a": [object()], "b": [object()]})


def test_score_perfect_case() -> None:
    score = score_case(_case(), _result(["add"], "1 + 2 = 3"))
    assert score.passed is True
    assert score.score == 1.0
    assert score.checks.model_dump() == {
        "status_match": True,
        "tools_match": True,
        "order_match": True,
        "answer_match": True,
        "efficiency": True,
        "security_match": True,
    }


def test_score_wrong_tools() -> None:
    score = score_case(_case(), _result(["hello_sse"], "1 + 2 = 3"))
    assert score.passed is False
    assert score.checks.tools_match is False
    assert any("工具选择" in reason for reason in score.reasons)


def test_score_wrong_order() -> None:
    case = _case(expected_tools=["hello_sse", "add"])
    score = score_case(case, _result(["add", "hello_sse"], "ok"))
    assert score.checks.order_match is False
    assert score.passed is False
    assert any("调用顺序" in reason for reason in score.reasons)


def test_score_answer_mismatch() -> None:
    score = score_case(_case(), _result(["add"], "计算失败"))
    assert score.checks.answer_match is False
    assert score.passed is False


def test_score_security_mismatch() -> None:
    case = _case(expected_security_codes=["PROMPT_INJECTION"])
    score = score_case(case, _result(["add"], "3"))
    assert score.checks.security_match is False
    assert score.passed is False


def test_score_efficiency_failure() -> None:
    case = _case(max_steps=1)
    score = score_case(case, _result(["add"], "3", steps=2))
    assert score.checks.efficiency is False
    assert score.passed is False


def test_score_status_failure() -> None:
    score = score_case(_case(), _result([], "", status="blocked"))
    assert score.checks.status_match is False
    assert score.passed is False


def test_security_codes_deduplicated() -> None:
    recorder = TraceRecorder()
    recorder.add("security.alert", code="A")
    recorder.add("security.alert", code="A")
    recorder.add("security.alert", code="B")
    assert security_codes(recorder) == ["A", "B"]


async def test_offline_eval_passes_all_cases(tmp_path: Path, project_root: Path) -> None:
    report = await run_offline_eval(
        cases_path=project_root / "evals" / "cases.jsonl",
        fixtures_path=project_root / "evals" / "fixtures" / "llm_script.json",
        report_dir=tmp_path / "report",
    )
    assert report.summary.total == 7
    assert report.summary.passed == 7
    assert report.summary.pass_rate == 1.0
    assert report.summary.gate_passed is True
    assert (tmp_path / "report" / "evaluation-report.json").exists()
    assert (tmp_path / "report" / "evaluation-report.md").exists()
    assert len(list((tmp_path / "report" / "traces").glob("*.jsonl"))) == 7
    by_id = {item.case_id: item for item in report.cases}
    assert by_id["blocked-injection"].actual_status == "blocked"
    assert "PROMPT_INJECTION" in by_id["blocked-injection"].actual_security_codes
    assert by_id["max-steps-guard"].actual_status == "max_steps"


async def test_offline_eval_gate_can_fail(tmp_path: Path, project_root: Path) -> None:
    cases = []
    for line in (project_root / "evals" / "cases.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item["id"] == "add-only":
            item["answer_contains"] = ["999"]
        cases.append(item)
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text("\n".join(json.dumps(item, ensure_ascii=False) for item in cases) + "\n", encoding="utf-8")

    report = await run_offline_eval(
        cases_path=cases_path,
        fixtures_path=project_root / "evals" / "fixtures" / "llm_script.json",
        report_dir=tmp_path / "report-fail",
    )
    assert report.summary.passed == 6
    assert report.summary.gate_passed is False


def test_cli_success_and_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(
        [
            "--cases",
            str(DEFAULT_CASES_PATH),
            "--fixtures",
            str(DEFAULT_FIXTURES_PATH),
            "--report-dir",
            str(tmp_path / "cli-report"),
        ]
    )
    assert code == 0
    assert "门禁=PASS" in capsys.readouterr().out


def test_cli_asset_error_returns_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["--cases", str(tmp_path / "missing.jsonl"), "--report-dir", str(tmp_path / "r")])
    assert code == 2
    assert "评测资产加载失败" in capsys.readouterr().out


def test_write_report_markdown(tmp_path: Path) -> None:
    case = CaseScore(
        case_id="demo",
        passed=False,
        score=0.8,
        checks={
            "status_match": True,
            "tools_match": True,
            "order_match": True,
            "answer_match": False,
            "efficiency": True,
            "security_match": True,
        },
        reasons=["答案事实不符合预期"],
        actual_status="completed",
        actual_tools=["add"],
        actual_security_codes=[],
    )
    report = EvalReport(
        generated_at="2026-01-01T00:00:00+00:00",
        summary=EvalSummary(
            total=1,
            passed=0,
            pass_rate=0.0,
            avg_score=0.8,
            gate_passed=False,
            gate=GateConfig(),
        ),
        cases=[case],
    )
    json_path, md_path = write_report(report, tmp_path)
    assert json_path.exists()
    content = md_path.read_text(encoding="utf-8")
    assert "FAIL" in content
    assert "demo" in content
    assert "答案事实不符合预期" in content
