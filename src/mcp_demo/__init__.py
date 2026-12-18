"""MCP ReAct Agent 核心包。

本包把原先散落在根目录的「配置 / 异常 / 日志 / Server / Agent」拆分为可独立测试、
可独立替换的模块，并在其上叠加六层质量保障体系：

1. 单元测试层：``tests/layer1_unit``
2. 协议规范层：``contracts.py`` + ``tests/layer2_protocol``
3. 语义一致性层：``semantics.py`` + ``tests/layer3_semantics``
4. 评测验证层：``evaluation.py`` + ``tests/layer4_evaluation``
5. 可观测性层：``telemetry.py`` / ``logging_setup.py`` + ``tests/layer5_observability``
6. 安全防护层：``security.py`` + ``tests/layer6_security``

模块之间保持单向依赖：config → security → tools → agent → server，
telemetry / redaction 作为横切能力被各层复用，禁止反向依赖，避免循环引用。
"""

from __future__ import annotations

# 包版本与项目版本保持一致，README 与 CI 中的徽章都引用这里
__version__ = "2.0.0"

__all__ = ["__version__"]
