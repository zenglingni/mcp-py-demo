# MCP Py Demo · 工业级 ReAct Agent
[![CI](https://github.com/zenglingni/mcp-py-demo/actions/workflows/ci.yml/badge.svg)](https://github.com/zenglingni/mcp-py-demo/actions/workflows/ci.yml)
> 
一个基于 **MCP（Model Context Protocol）** 与 **ReAct** 模式的智能 Agent 工程实践项目。
> 从「能跑的 Demo」重构为「可测试、可观测、可上线的工业级项目」。

![CI](https://github.com/你的用户名/mcp-py-demo/workflows/CI/badge.svg)
![Python](https://badgen.net/badge/python/3.11%20%7C%203.12/blue)
![Tests](https://badgen.net/badge/tests/5%20passed/green)
![License](https://badgen.net/badge/license/MIT/blue)

---

## 目录

- [项目亮点](#-项目亮点)
- [架构设计](#-架构设计)
- [核心特性](#-核心特性)
- [快速开始](#-快速开始)
- [测试](#-测试)
- [CI / CD](#-cicd)
- [项目结构](#-项目结构)
- [踩坑记录](#-踩坑记录)
- [面试高频问答](#-面试高频问答)
- [路线图](#-路线图)
- [许可证](#-许可证)

---

## ✨ 项目亮点

| 维度 | Demo 级别 | 本项目（工业级） |
|------|-----------|------------------|
| 代码结构 | 逻辑堆在单文件 | 配置 / 异常 / 日志 / Server / Agent 分层解耦 |
| 配置管理 | `os.getenv` 散落各处 | Pydantic Settings，类型安全 + 测试模式隔离 |
| 错误处理 | `try/except` 裸奔 | 分层自定义异常 + 自我纠错闭环 |
| 可观测性 | `print` 调试 | 结构化日志 + `trace_id` 全链路追踪 |
| 测试 | 手动跑 + `print` | pytest 全覆盖：单测 / 参数化 / Mock / 集成，5 用例全绿 |
| 工程化 | 无 | GitHub Actions 流水线，多版本矩阵 + 依赖缓存 |

**关键指标**：`5 passed in 0.41s`，零网络、零 Token 消耗、零 warning。

---

## 🏗️ 架构设计

### 整体链路

```
用户提问
   │
   ▼
┌──────────────────────────────────────────────┐
│  ReAct Agent  (llm_mcp_react_agent.py)        │
│                                                │
│  配置: config.py       (Pydantic + 测试模式)   │
│  日志: logger.py       (trace_id 全链路)       │
│  异常: exceptions.py   (分层异常体系)          │
│                                                │
│   ① LLM 思考 (DeepSeek / OpenAI 兼容接口)      │
│          │                                     │
│          ▼                                     │
│   ② 有 tool_calls ? ──── 否 ────▶ 输出最终回答 │
│          │是                                   │
│          ▼                                     │
│   ③ 执行 MCP 工具 (streamablehttp_client)     │
│       ├─ 成功 → 结果入消息历史                 │
│       └─ 失败 → 错误信息反哺 (自我纠错)        │
│          │                                     │
│          ▼                                     │
│   ④ 结果回灌 LLM ────▶ 回到 ①                 │
│      (最多 max_agent_steps 轮，防死循环)       │
└──────────────────────────────────────────────┘
          │ MCP Streamable-HTTP
          ▼
┌──────────────────────────────┐
│  MCP Server (mcp_sse_server) │
│   • hello_sse(name)          │
│   • add(a, b)                │
└──────────────────────────────┘
```

### 设计原则

1. **依赖倒置**：Agent 依赖抽象的 MCP 客户端，不耦合具体传输实现。
2. **关注点分离**：配置、日志、异常、业务各自成模块，可独立替换。
3. **环境隔离**：生产 / 测试配置通过 `MCP_DEMO_TEST_MODE` 开关切换。
4. **故障可恢复**：工具异常不中断循环，而是反馈给 LLM 自我修正。

---

## 🚀 核心特性

### 1. ReAct 循环 + 自我纠错

`llm_mcp_react_agent.py` 实现了标准的 ReAct（Reason + Act）循环：

- **并行工具调用**：一次 LLM 响应可包含多个 `tool_call`。
- **自我纠错**：工具执行异常时，错误信息作为 `role:tool` 消息回灌，LLM 下一轮自动修正参数重试。
- **最大步数保护**：`max_agent_steps` 防止死循环耗尽资源。

### 2. 类型安全的配置管理

`config.py` 基于 `pydantic-settings`：

- 自动加载 `.env`，支持环境变量覆盖
- 启动时校验必填项（如 API Key 格式）
- **测试模式**：`MCP_DEMO_TEST_MODE=1` 时注入占位凭证，CI 零配置可跑

### 3. 结构化日志 + 链路追踪

`logger.py` 使用 `ContextVar` 存储 `trace_id`，每条日志自动携带：

```
23:11:46 | INFO  | mcp_demo | tid=c6c57e9b | [step=2] 请求 LLM
```

一次 Agent 调用全链路可追溯，排查问题效率显著提升。

### 4. 分层异常体系

```python
MCPDemoError            # 基类
├── MCPConnectionError  # 连接失败
├── ToolExecutionError  # 工具执行失败
└── AgentMaxStepsError  # 超过最大步数
```

上层可统一 `except MCPDemoError`，也可精确捕获子类。

---

## 📦 快速开始

### 环境要求

- Python 3.11 / 3.12
- 一个 DeepSeek API Key（或任意 OpenAI 兼容服务）

### 1. 克隆与安装

```bash
git clone https://github.com/你的用户名/mcp-py-demo.git
cd mcp-py-demo
pip install -r requirements.txt
```

> ⚠️ 本项目锁定 `mcp==1.9.0`。SDK 1.x 迭代期命名不稳定，降级/升级请先核对导出符号（见[踩坑记录](#-踩坑记录)）。

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入真实 DEEPSEEK_API_KEY
```

`.env` 示例：

```env
DEEPSEEK_API_KEY=sk-你的真实key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-chat
MCP_STREAMABLE_URL=http://127.0.0.1:8002/mcp
```

### 3. 启动 MCP Server（终端 1）

```bash
python mcp_sse_server.py
# 看到 "启动 MCP Server on http://127.0.0.1:8002" 即成功
```

### 4. 运行 Agent（终端 2）

```bash
python llm_mcp_react_agent.py
```

预期输出（节选）：

```
[trace_id=xxxx] 用户提问: 帮我跟王五打个招呼，再计算 123 + 456
MCP 连接成功
获取到 2 个工具
[step=1] LLM 请求 2 个工具
工具 hello_sse 返回: ✅ Hello 王五 ...
工具 add 返回: 579
[step=2] 最终回答: 已经跟王五打过招呼，123 + 456 = 579
```

---

## 🧪 测试

### 运行白盒测试（无需启动 Server，零网络）

```bash
cd pytest
pytest test_unit_agent.py test_agent_self_correction.py test_tool_routing.py -v
```

预期结果：

```
============================== 5 passed in 0.41s ==============================
```

### 运行黑盒测试（需先启动 Server）

```bash
# 终端 1
python mcp_sse_server.py

# 终端 2
cd pytest
pytest test_mcp_server_blackbox.py -v
```

### 测试矩阵

| 测试文件 | 覆盖场景 | 是否需要 Server |
|----------|----------|-----------------|
| `test_unit_agent.py` | ReAct 正常两轮闭环 | ❌ |
| `test_agent_self_correction.py` | 工具报错 → 反哺 → 修正 → 成功 | ❌ |
| `test_tool_routing.py` | 意图路由（参数化 3 例） | ❌ |
| `test_mcp_server_blackbox.py` | 真实 JSON-RPC 握手 | ✅ |

### 覆盖率

```bash
pip install pytest-cov
pytest --cov=. --cov-report=term-missing
```

---

## 🔄 CI / CD

`.github/workflows/ci.yml` 定义了推送即跑的流水线：

- **触发**：push / PR 到 `main`、`master`
- **矩阵**：Python 3.11 × 3.12
- **步骤**：checkout → setup-python（含 pip 缓存）→ 装依赖 → 注入测试模式 → 跑白盒测试 → Ruff lint（非阻塞）

```yaml
strategy:
  matrix:
    python-version: ["3.11", "3.12"]
```

徽章会实时反映构建状态（见顶部）。

---

## 📁 项目结构

```
mcp-py-demo/
├── .env.example              # 环境变量模板
├── .gitignore                # 护住 .env
├── requirements.txt          # 依赖（锁定 mcp==1.9.0）
├── conftest.py               # 根目录：sys.path 注入
├── config.py                 # Pydantic Settings 配置
├── exceptions.py             # 分层异常体系
├── logger.py                 # 结构化日志 + trace_id
├── mcp_sse_server.py         # MCP Server（hello / add）
├── llm_mcp_react_agent.py    # ReAct Agent 核心
├── .github/workflows/ci.yml  # CI 流水线
├── pytest/
│   ├── pytest.ini
│   ├── conftest.py           # 测试模式 + 共享 fixtures
│   ├── test_unit_agent.py
│   ├── test_agent_self_correction.py
│   ├── test_tool_routing.py
│   └── test_mcp_server_blackbox.py
└── README.md
```

---

## 🐞 踩坑记录

> 从首个报错到全绿，实际踩了 5 个真实坑。这些比背答案更能体现排障能力。

### 坑 1：`No module named 'llm_mcp_react_agent'`

- **现象**：pytest 在 `pytest/` 子目录运行，import 根目录模块失败。
- **根因**：pytest 的 `rootdir` 落在子目录，`sys.path` 不含项目根。
- **解决**：根目录加 `conftest.py`，`sys.path.insert(0, ...)`；测试文件顶部也补一行双保险。

### 坑 2：`cannot import name 'streamable_http_client'`

- **现象**：`ImportError: cannot import name 'streamable_http_client' from 'mcp.client.streamable_http'`
- **根因**：该 SDK 版本实际导出名是**全小写** `streamablehttp_client`。
- **排查**：`python -c 'from mcp.client import streamable_http as m; print(dir(m))'`
- **解决**：`from mcp.client.streamable_http import streamablehttp_client as streamable_http_client`（起别名，业务代码零改动）。

### 坑 3：`ValidationError: deepseek_api_key Field required`

- **现象**：跑测试时 Pydantic 报错，缺 `DEEPSEEK_API_KEY`。
- **根因**：测试环境强依赖真实凭证；且 `.env` 在上一级读不到。
- **解决**：引入 `MCP_DEMO_TEST_MODE` 开关注入占位值 + `.env` 路径向上查找容错。

### 坑 4：`python-dotenv could not parse statement starting at line 1`

- **现象**：收集测试时一条 dotenv 警告。
- **根因**：`.env` 含不规整行（如带空格的赋值、非 `#` 注释）。
- **解决**：非阻塞，可忽略；追求整洁则规范 `.env` 为 `KEY=value` 纯格式。

### 坑 5：`AgentMaxStepsError: 10`（最有含金量）

- **现象**：`test_tool_routing` 中「需调工具」的两例跑满 10 步崩溃。
- **根因**：Mock 用了静态 `return_value`，每轮都返回 `tool_calls`，ReAct 循环永远收敛不了。
- **解决**：改用 `side_effect=[工具轮, 结论轮]` 提供**响应序列**，第 2 轮返回无 `tool_calls` 的最终回答。
- **启示**：**有状态循环的正确测法是用状态序列驱动 Mock**，而非静态值。

---

## 💡 面试高频问答

**Q1：Agent 怎么实现自我纠错？**
A：捕获工具执行异常，把错误信息作为 `role:tool` 消息回灌进消息历史，LLM 下一轮据此修正参数重试。测试 `test_agent_self_correction.py` 完整覆盖了「错参 → 报错 → 反哺 → 修正 → 成功」链路。

**Q2：有状态循环（ReAct）怎么测？**
A：不能用静态 `return_value`（会让每轮都拿到 `tool_calls` 而死循环）。用 `side_effect` 提供响应序列，模拟「先调工具、再给结论」的多轮行为。

**Q3：配置和凭证怎么隔离？**
A：`pydantic-settings` 统一管理；生产强制校验，测试通过 `MCP_DEMO_TEST_MODE` 开关注入占位凭证；`.env` 永不上传，CI 零配置可跑。

**Q4：MCP 协议踩过什么坑？**
A：SDK 命名不统一——client 侧是 `streamablehttp_client`，server 侧是 `streamable_http_app`；`inputSchema` 属性名跨版本有差异。用 `dir(module)` 查真实导出符号是最快的排查手段。

**Q5：为什么 `max_agent_steps` 是必需品？**
A：ReAct 是循环结构，LLM 可能持续返回 `tool_calls` 无法收敛。步数上限是防止死循环耗尽 Token / 资源的安全阀。

---

## 🗺️ 路线图

- [ ] 接入真实业务 MCP（如 flomo / 文件系统）替换 demo 工具
- [ ] 结构化日志接入 JSON 输出 + 日志采集
- [ ] 覆盖率门禁（`pytest-cov` + 阈值）
- [ ] `filterwarnings = error` 把警告变错误，倒逼整洁
- [ ] 多 Agent 协作 / 流式输出

---

## 📄 许可证

[MIT](./LICENSE)

---

<p align="center">Made with ❤️ by zenglingni · 一个从 Demo 到工业级的 MCP Agent 实践</p>
