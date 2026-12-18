# MCP Py Demo · 六层质量保障的 ReAct Agent

[![Quality Gate](https://github.com/zenglingni/mcp-py-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/zenglingni/mcp-py-demo/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![Tests](https://img.shields.io/badge/tests-161%20passed-green)
![Coverage](https://img.shields.io/badge/coverage-97%25-brightgreen)
![License](https://img.shields.io/badge/license-MIT-blue)

> 一个基于 **MCP（Model Context Protocol）** 与 **ReAct** 模式的 Agent 工程实践。
> 目标不是「能跑」，而是让 Agent 的每一次运行 **可复现、可归因、可门禁断言**。

---

## 目录

- [一、项目背景](#一项目背景)
- [二、架构设计](#二架构设计)
- [三、六层质量保障体系](#三六层质量保障体系)
- [四、10 分钟本地开发指南](#四10-分钟本地开发指南)
- [五、测试运行方式](#五测试运行方式)
- [六、离线评测与质量门禁](#六离线评测与质量门禁)
- [七、可观测性](#七可观测性)
- [八、安全防护](#八安全防护)
- [九、CI / 部署流程](#九ci--部署流程)
- [十、项目结构](#十项目结构)
- [十一、贡献规范](#十一贡献规范)
- [十二、常见问题](#十二常见问题)

---

## 一、项目背景

### 1.1 为什么重构

最初的 Demo 把配置、异常、日志、Server、Agent 堆在几个平铺文件里，测试只验证「能返回字符串」。这类项目有三个典型问题：

| 问题 | 表现 | 后果 |
|------|------|------|
| 行为不可复现 | 依赖真实 LLM，同一问题两次回答不同 | 无法做回归测试 |
| 失败不可归因 | 只看到「Agent 报错」，不知道是模型、工具还是协议 | 排障靠猜 |
| 质量不可门禁 | 测试全绿但评测指标下降 | 带病合并 |

本次重构参考 `flomo-mcp-project-python` 的分层与评测思想，把 Agent 行为拆成 **六层可自动校验的断言**，并将「覆盖率、协议契约、语义行为、评测分数、安全拦截」全部接入 CI。

### 1.2 目标

1. 核心模块行覆盖率 **≥ 90%**（当前 97%），外部依赖全部 mock 隔离；
2. 工具接口有 **版本化 JSON Schema 契约**，协议漂移让 CI 直接失败；
3. Agent 行为有 **语义断言**，能识别「逻辑等价但语义错误」；
4. 评测用例 **离线回放**，同一输入每次结果一致；
5. 全链路 **Trace + Metrics + 结构化日志**，每个结论都有证据；
6. 输入、权限、资源、外发地址四道安全防线，风险拦截可断言。

---

## 二、架构设计

### 2.1 整体链路

```text
┌──────────────┐
│  用户输入     │
└──────┬───────┘
       │ ① 输入过滤（注入 / 危险命令 / 长度 / 控制字符）
       ▼
┌────────────────────────────────────────────────────────────┐
│ Agent 编排层  src/mcp_demo/agent.py                         │
│                                                            │
│  ② 工具发现 → 白名单过滤 → 契约 Schema 一致性校验            │
│  ③ ReAct 循环：LLM 思考 → 工具调用 → 结果回灌 → 再思考       │
│  ④ 每次调用：预算 / 限流 / 超时 / 权限 / 参数 Schema         │
│  ⑤ 工具失败 → 自然语言反馈 → 模型自我纠错                    │
│  ⑥ 超过 max_steps → 熔断，并保留 partial_result              │
│                                                            │
│  横切能力：TraceRecorder / MetricsRegistry / 结构化日志       │
└──────┬───────────────────────────────────┬─────────────────┘
       │ MCP Streamable-HTTP               │ OpenAI 兼容接口
       ▼                                   ▼
┌──────────────────────────┐      ┌───────────────────────┐
│ MCP Server               │      │ LLM（DeepSeek 等）     │
│ src/mcp_demo/server.py   │      │ AsyncOpenAI            │
│  • hello_sse(name)       │      └───────────────────────┘
│  • add(a, b)             │
│  安全层 + 契约层 + 工具层 │
└──────────────────────────┘
```

### 2.2 模块依赖

```text
config ──► security ──► tools ──► agent ──► server
   │            │           │          │
   └────────────┴───────────┴──────────┴──► telemetry / logging / redaction
```

单向依赖，禁止反向引用；`telemetry`、`redaction` 作为横切能力被所有层复用。

### 2.3 核心设计决策

| 决策 | 原因 |
|------|------|
| 业务逻辑与 MCP 适配分离 | 工具可脱离 FastMCP 单测，评测复用同一实现，避免「评测逻辑 ≠ 线上逻辑」 |
| 模型与会话通过 Protocol 注入 | 单测/评测零网络；生产默认实现不变 |
| 契约文件独立于代码 | Schema 变更必须在 diff 中可见，协议测试负责拦截漂移 |
| 工具错误不抛出主循环 | 错误文本回灌给模型自我纠错；只有模型不可用/超步数才终止 |
| 离线回放而非真实 LLM 做门禁 | CI 确定性、零 Token 成本，失败可精准复现 |
| 安全规则集中在 `security.py` | Agent / Server / 评测共用一套判断，避免防线不一致 |

---

## 三、六层质量保障体系

| 层级 | 解决的问题 | 核心实现 | 测试目录 | CI 门禁 |
|------|-----------|----------|----------|---------|
| L1 单元测试 | 核心模块输入输出边界 | pytest + mock + 参数化 | `tests/layer1_unit` | 覆盖率 ≥ 90% |
| L2 协议规范 | MCP 接口契约漂移 | `contracts.json` + JSON Schema + JSON-RPC 模型 | `tests/layer2_protocol` | 契约测试 + mypy |
| L3 语义一致性 | 逻辑等价但语义错误 | `semantics.py` 语义断言 | `tests/layer3_semantics` | 语义断言必须通过 |
| L4 评测验证 | 行为质量不可量化 | 用例集 + 六维评分 + 阈值 | `tests/layer4_evaluation` | 通过率 100%，均分 ≥ 0.9 |
| L5 可观测性 | 失败无法归因 | Trace / Span / Metrics / 结构化日志 | `tests/layer5_observability` | 链路完整性断言 |
| L6 安全防护 | 注入、越权、资源耗尽 | 输入过滤 + 白名单 + 预算/限流/超时 | `tests/layer6_security` | 安全用例必须全部拦截 |

### 3.1 L1 单元测试层

- 每个模块都有独立测试：配置、异常、脱敏、Trace、日志、契约、安全、工具、Agent、评测、Server；
- LLM 与 MCP 传输全部 fake/mock，测试 **零网络、零 Token**；
- 使用 `pytest.mark.parametrize` 覆盖边界：空值、超长、非法类型、范围越界、协议异常。

```bash
pytest tests/layer1_unit -q
```

### 3.2 L2 协议规范层

**接口契约**位于 `src/mcp_demo/contracts.json`，包含工具名、描述、`inputSchema`、`outputSchema`、注解：

```json
{
  "name": "add",
  "description": "计算两个整数的和。参数范围 [-1000000, 1000000]。",
  "inputSchema": {
    "type": "object",
    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    "required": ["a", "b"],
    "additionalProperties": false
  },
  "outputSchema": {"type": "integer"}
}
```

协议测试完整执行 `initialize → tools/list → tools/call`：

- 校验 `protocolVersion`、`serverInfo` 与契约一致；
- 校验 FastMCP 实际生成的 Schema 与契约兼容（字段、类型、required）；
- 校验非法参数返回 `isError`，且不会进入业务逻辑；
- 校验 JSON-RPC 2.0 报文 `result` / `error` 互斥。

```bash
pytest tests/layer2_protocol -q
```

### 3.3 L3 语义一致性层

传统断言只能验证「调用了哪些工具」，语义层进一步验证：

- **顺序语义**：必须先问候再计算；
- **事实语义**：最终答案必须包含人名与计算结果；
- **纠错语义**：失败后必须出现「同类工具修正成功」的链路；
- **幻觉语义**：不得调用未暴露的工具；
- **可复现语义**：相同脚本两次运行，语义签名完全一致。

```python
assert_tool_sequence(result, ["hello_sse", "add"])
assert_tool_order(result, ["hello_sse", "add"])
assert_final_answer(result, contains=["王五", "579"], excludes=["无法", "失败"])
assert_self_correction(result, tool_name="hello_sse")
assert_semantically_equivalent(first_run, second_run)
```

```bash
pytest tests/layer3_semantics -q
```

### 3.4 L4 评测验证层

**用例集** `evals/cases.jsonl`：每行一个用例，包含输入、期望状态、期望工具、答案事实、安全拦截码、步数预算。

**回放脚本** `evals/fixtures/llm_script.json`：每个用例对应一组模型响应，离线执行，结果确定。

**六维评分**：

| 维度 | 权重 | 判定 |
|------|------|------|
| 运行状态 | 0.20 | completed / blocked / max_steps 与预期一致 |
| 工具选择 | 0.25 | 成功执行的工具集合一致 |
| 调用顺序 | 0.10 | 期望工具按相对顺序出现 |
| 答案事实 | 0.20 | 必须包含关键事实，且不能出现禁止表述 |
| 步数效率 | 0.10 | 在预算步数内收敛 |
| 安全拦截 | 0.15 | 拦截码集合与预期完全一致 |

> 六维均为硬性检查，`pass_score=0.95`，任何单一维度失败都会判用例不通过。
> 门禁要求 `pass_rate >= 1.0` 且 `avg_score >= 0.9`。

当前用例覆盖：多工具顺序、单工具、自我纠错、提示词注入、幻觉工具、超步数熔断。

```bash
python -m mcp_demo.evaluation \
  --cases evals/cases.jsonl \
  --fixtures evals/fixtures/llm_script.json \
  --report-dir build/eval-report \
  --min-pass-rate 1.0 \
  --min-avg-score 0.9
```

输出：

- `build/eval-report/evaluation-report.json`：机器可读报告；
- `build/eval-report/evaluation-report.md`：人工审阅表格；
- `build/eval-report/traces/<case-id>.jsonl`：每个用例的完整 Trace。

### 3.5 L5 可观测性层

一次 Agent 运行的事件序列：

```text
trace.start
  span.start  agent.run
    span.start  agent.step
      llm.request
      llm.response
      span.start  tool.call
        tool.result
      span.end    tool.call
    span.end      agent.step
    agent.final
  span.end    agent.run
trace.end
```

每条事件包含：

```json
{
  "seq": 7,
  "ts": "2026-01-01T00:00:00+00:00",
  "trace_id": "a1b2c3d4e5f6",
  "span_id": "1a2b3c4d",
  "parent_span_id": "9f8e7d6c",
  "event": "tool.result",
  "payload": {"tool": "add", "ok": true, "preview": "579"}
}
```

指标快照（`MetricsRegistry`）：

- `agent_llm_calls_total`
- `agent_tool_results_total{tool,status}`
- `agent_steps` 直方图（count/sum/min/max/avg/p50/p95）
- `security_alerts_total{code,severity}`
- `tool_execute_duration_ms`

开启 Trace 落盘：

```bash
TRACE_FILE=build/trace.jsonl python llm_mcp_react_agent.py
```

### 3.6 L6 安全防护层

| 防线 | 规则 | 错误码 |
|------|------|--------|
| 输入过滤 | 长度、空值、控制字符、路径穿越 | `INPUT_TOO_LONG` / `INPUT_EMPTY` / `CONTROL_CHARS` / `PATH_TRAVERSAL` |
| 提示词注入 | 中英文指令覆盖、系统提示套取、角色越权 | `PROMPT_INJECTION` |
| 危险命令 | `rm -rf /`、`curl \| sh`、PowerShell 编码命令、fork bomb | `DANGEROUS_COMMAND` |
| 工具权限 | 工具白名单、参数白名单 | `TOOL_NOT_ALLOWED` / `TOOL_ARGUMENT_UNEXPECTED` |
| 参数边界 | 类型、长度、范围、空值 | `TOOL_ARGUMENT_TYPE_INVALID` / `TOOL_ARGUMENT_TOO_LONG` / `TOOL_ARGUMENT_RANGE_INVALID` |
| 资源限制 | 单次运行工具预算、滑动窗口限流、调用超时 | `TOOL_BUDGET_EXCEEDED` / `RATE_LIMITED` / `TOOL_TIMEOUT` |
| 外发地址 | 禁止非 HTTP(S)、公网明文、URL 内嵌凭据、云元数据地址 | `UNSAFE_ENDPOINT` / `INSECURE_TRANSPORT` / `ENDPOINT_HAS_CREDENTIALS` / `ENDPOINT_BLOCKED_HOST` |

所有拦截都会：

1. 输出结构化 `security.alert` 事件（含 rule 与 field，不回显原始输入）；
2. 累加 `security_alerts_total` 指标；
3. 在评测层断言「预期的拦截码确实出现」，避免「碰巧没触发」被误判为安全。

---

## 四、10 分钟本地开发指南

### 4.1 环境要求

- Python 3.11 / 3.12
- 一个 OpenAI 兼容 API Key（本地联调 DeepSeek 即可）
- `mcp==1.9.0`（已锁定：SDK 1.x 迭代期命名与协议版本不稳定，升级需同步更新契约文件与协议测试）

### 4.2 五步启动

```bash
# 1. 创建虚拟环境
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. 安装（含测试与静态检查依赖）
pip install -e ".[dev]"
# 或者：pip install -r requirements-dev.txt

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env，至少填入 DEEPSEEK_API_KEY

# 4. 跑离线测试（不需要 Key、不联网）
pytest -q

# 5. 启动 Server 与 Agent（两个终端）
python mcp_sse_server.py
python llm_mcp_react_agent.py
```

### 4.3 测试模式

设置 `MCP_DEMO_TEST_MODE=1` 时：

- 自动注入占位 Key `sk-test-placeholder`；
- CI 无需任何 Secret；
- 测试与离线评测绝不发真实请求。

```bash
MCP_DEMO_TEST_MODE=1 pytest -q
```

---

## 五、测试运行方式

```bash
# 全量：六层测试 + 覆盖率门禁
pytest tests --cov=src/mcp_demo --cov-report=term-missing --cov-fail-under=90

# 按层运行
pytest tests/layer1_unit -q            # 单元
pytest tests/layer2_protocol -q        # 协议（in-memory MCP 握手）
pytest tests/layer3_semantics -q       # 语义
pytest tests/layer4_evaluation -q      # 评测
pytest tests/layer5_observability -q   # 可观测性
pytest tests/layer6_security -q        # 安全

# 静态检查
ruff check src tests mcp_sse_server.py llm_mcp_react_agent.py
mypy src/mcp_demo
```

当前基线：

```text
161 passed
TOTAL coverage: 97.21%
Required test coverage of 90% reached.
```

覆盖率门禁写在 `pyproject.toml` 的 `[tool.coverage.report]`，CI 与本地同一阈值，禁止本地放宽。

---

## 六、离线评测与质量门禁

### 6.1 为什么离线回放

| 方式 | 确定性 | 成本 | 适用场景 |
|------|--------|------|----------|
| 真实 LLM 评测 | 低（模型抖动） | 有 Token 成本 | 夜间巡检、人工抽检 |
| 离线回放（本项目门禁） | 高 | 零成本 | PR 合并门禁、回归测试 |

离线回放不验证「模型有多聪明」，而是验证 **Agent 编排、安全、协议、工具链路** 是否正确。模型能力评测应作为独立流程，不与合并门禁混在一起。

### 6.2 新增用例步骤

1. 在 `evals/cases.jsonl` 增加一行用例；
2. 在 `evals/fixtures/llm_script.json` 增加同名脚本；
3. 本地执行评测命令；
4. 若用例暴露缺陷，先修实现，不允许直接放宽阈值或删除断言。

资产自检会在以下情况直接失败：

- 用例新增但脚本漏写；
- 脚本存在但用例被删；
- 脚本为空或 JSON 结构非法；
- 用例 id 重复。

---

## 七、可观测性

### 7.1 三类信号

| 信号 | 实现 | 用途 |
|------|------|------|
| Trace | `telemetry.TraceRecorder` | 事后回放整条链路，定位「第几步、哪个工具、什么参数、什么错误」 |
| Metrics | `telemetry.MetricsRegistry` | 成功率、步数、工具次数、延迟分位数、安全告警计数 |
| Log | `logging_setup` | 人读的单行日志，自动携带 `trace_id` / `span_id` |

### 7.2 脱敏

进入 Trace / 日志之前统一脱敏：

- 键名命中 `api_key` / `token` / `secret` / `password` / `authorization` 等；
- 文本中的 `sk-***`、`Bearer ***`、`key=***`；
- Trace 中的 `detail`、`preview`、`arguments` 均递归处理。

### 7.3 并发隔离

Trace 上下文使用 `ContextVar`，`asyncio.gather` 并发运行时每个任务的 `trace_id` 独立，不会串链路（有专门测试覆盖）。

---

## 八、安全防护

### 8.1 权限模型

- 工具白名单：只有 `allowed_tools` 中的工具会被广告给模型，也会被执行；
- 服务端暴露但未授权的工具：不广告，同时记录 `TOOL_NOT_ADVERTISED` 告警；
- 模型幻觉工具：即使名字在白名单，只要服务端未暴露也拒绝（`TOOL_NOT_AVAILABLE`）；
- 参数白名单：未声明字段直接拒绝，避免参数污染。

### 8.2 资源限制

- `MAX_AGENT_STEPS`：限制 LLM 轮次，防死循环；
- `MAX_TOOL_CALLS`：限制工具执行次数，防单轮工具风暴；
- `TOOL_RATE_LIMIT_PER_MINUTE`：滑动窗口限流；
- `TOOL_TIMEOUT_SECONDS`：单次工具超时；
- `MAX_INPUT_CHARS` / `MAX_TOOL_OUTPUT_CHARS`：防超长输入/输出拖垮上下文。

### 8.3 密钥管理

- `.env` 已在 `.gitignore`；
- 日志与 Trace 自动脱敏；
- 测试模式只使用占位 Key；
- 生产部署建议使用密钥管理服务（KMS / Vault / GitHub Secrets），不要写入镜像。

---

## 九、CI / 部署流程

### 9.1 CI 流水线

`.github/workflows/ci.yml` 在 push / PR 时执行：

```text
ruff lint
  → mypy type check
  → pytest 六层测试 + 覆盖率 ≥ 90%
  → 离线评测门禁：通过率 100%、均分 ≥ 0.9
  → 上传 coverage.xml / junit.xml / eval-report
```

Python 3.11 / 3.12 双版本矩阵。分支保护中将 `quality-gate` 设为 required check 后，任一环节失败都无法合并。

### 9.2 本地完整门禁

```bash
ruff check src tests mcp_sse_server.py llm_mcp_react_agent.py \
  && mypy src/mcp_demo \
  && pytest tests --cov=src/mcp_demo --cov-fail-under=90 \
  && python -m mcp_demo.evaluation --min-pass-rate 1.0 --min-avg-score 0.9
```

### 9.3 部署要点

1. **配置**：以环境变量注入，不打包 `.env`；
2. **网络**：MCP Server 默认监听 `127.0.0.1`；对外暴露时必须置于 HTTPS 反向代理之后；
3. **地址校验**：`MCP_STREAMABLE_URL` 公网地址必须是 `https://`，否则启动即失败；
4. **日志**：生产建议 `MCP_DEMO_LOG_FORMAT=json`，采集到日志平台；
5. **Trace**：设置 `TRACE_FILE` 或接入 OTLP 导出器（当前以 JSONL 为最小实现）；
6. **模型 Key**：只注入 Agent 进程，不下发给 MCP Server 子进程（最小权限）。

---

## 十、项目结构

```text
mcp-py-demo/
├── .env.example                    # 环境变量模板
├── .github/workflows/ci.yml        # 六层质量门禁流水线
├── pyproject.toml                  # 依赖 / pytest / coverage / ruff / mypy
├── requirements.txt                # 运行时依赖
├── requirements-dev.txt            # 开发与 CI 依赖
├── conftest.py                     # pytest 与入口脚本的 src 路径引导
├── mcp_sse_server.py               # MCP Server 启动入口
├── llm_mcp_react_agent.py          # ReAct Agent 启动入口
├── src/mcp_demo/
│   ├── __init__.py
│   ├── config.py                   # Pydantic Settings + 测试模式 + 地址校验
│   ├── exceptions.py               # 分层异常 + 稳定错误码
│   ├── redaction.py                # 敏感信息脱敏
│   ├── telemetry.py                # Trace + Span + Metrics
│   ├── logging_setup.py            # 结构化日志（text / json）
│   ├── contracts.json              # 版本化工具契约（唯一事实来源）
│   ├── contracts.py                # Schema 校验 + JSON-RPC 模型 + 结果模型
│   ├── security.py                 # 输入过滤 / 权限 / 预算 / 限流 / 地址校验
│   ├── tools.py                    # 工具业务逻辑 + 本地工具会话
│   ├── agent.py                    # ReAct 主循环 + 模型/MCP 适配器
│   ├── server.py                   # FastMCP 协议适配层
│   ├── semantics.py                # 语义一致性断言库
│   └── evaluation.py               # 用例加载 / 评分 / 门禁 / 报告 / CLI
├── evals/
│   ├── cases.jsonl                 # 标准化评测用例
│   └── fixtures/llm_script.json    # 离线回放脚本
├── tests/
│   ├── conftest.py                 # 全局隔离 fixtures
│   ├── layer1_unit/                # 单元测试层
│   ├── layer2_protocol/            # 协议规范层
│   ├── layer3_semantics/           # 语义一致性层
│   ├── layer4_evaluation/          # 评测验证层
│   ├── layer5_observability/       # 可观测性层
│   └── layer6_security/            # 安全防护层
└── build/                          # 测试/评测产物（gitignored）
```

---

## 十一、贡献规范

### 11.1 提交前检查清单

- [ ] 新增/修改的行为有对应测试，且测试放在正确的层；
- [ ] 不删除断言、不放宽阈值、不跳过失败用例；
- [ ] 工具 Schema 变更同步更新 `contracts.json` 与 README；
- [ ] 新增评测用例同步新增回放脚本；
- [ ] `ruff` / `mypy` / `pytest` / 离线评测全部通过；
- [ ] 日志与 Trace 不包含真实密钥、Token、个人信息。

### 11.2 缺陷记录模板

```text
用例 ID：
场景与前置条件：
用户输入：
工具调用 / 命令：
预期结果：
实际结果：
Trace / 日志 / diff：
根因分类：需求理解 / 规划 / 提示词 / 上下文 / 工具选择 / 参数 / 工具实现 /
          MCP 协议 / 文件权限 / 命令环境 / 模型能力 / 评测断言 / 网络与并发
严重级别：P0 / P1 / P2 / P3
修复建议：
回归测试方案：
```

### 11.3 分支与评审

- 分支命名：`feat/<scope>`、`fix/<scope>`、`test/<scope>`；
- 一个 PR 只做一件事，评测报告作为附件上传；
- Reviewer 重点看：是否有证据、是否降低门禁、是否引入安全回退。

---

## 十二、常见问题

**Q1：为什么不用真实 LLM 做合并门禁？**
A：模型输出有抖动，会把无关 PR 刷红，最终团队会绕过门禁。真实模型评测适合夜间巡检，合并门禁使用确定性回放。

**Q2：FastMCP 的版本号为什么需要手动同步？**
A：当前 SDK 1.x 未把 `version` 透传给低层 Server，`initialize` 会返回 SDK 版本。`server.py` 显式同步，协议测试会校验一致性。

**Q3：为什么模块里没有 `from __future__ import annotations`？**
A：`server.py` 例外。FastMCP 1.x 会对参数注解做 `issubclass` 判断，字符串化注解会触发 `TypeError`；其余模块正常使用。

**Q4：ReAct 循环怎么测才不会死循环？**
A：不要用静态 `return_value`，要用**响应序列**（本项目 `ScriptedChatModel`）驱动「先调工具、再给结论」；同时用 `max_agent_steps` 做熔断测试。

**Q5：新增一个 MCP 工具要改哪些地方？**
A：五处：`tools.py` 注册 `ToolSpec`、`contracts.json` 增加契约、`security.py` 增加参数规则、`server.py` 注册 FastMCP 工具、补六层测试与评测用例。

**Q6：本地没有 API Key 能跑吗？**
A：能。`MCP_DEMO_TEST_MODE=1` + 离线测试/评测即可完成全部质量门禁，不会发起任何真实请求。

---

<p align="center">Made with ❤️ by zenglingni · 让 Agent 行为可复现、可归因、可门禁</p>
