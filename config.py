"""
配置管理模块

改进点：
1. .env 路径容错：从多个候选位置查找，避免 cwd 不同导致读不到
2. 测试模式：设置 MCP_DEMO_TEST_MODE=1 时，跳过 API Key 强制校验
   （纯 Mock 单元测试不需要真实 Key）
"""
import os
from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ============ 定位 .env 文件（向上查找，兼容不同 cwd） ============
def _find_env_file() -> str:
    """从当前目录向上查找 .env，找不到则返回默认名（交由 pydantic 处理）"""
    # 候选路径：当前目录 → 父目录 → 父目录的父目录
    candidates = [
        Path.cwd() / ".env",
        Path(__file__).parent / ".env",          # config.py 所在目录（项目根）
        Path(__file__).parent.parent / ".env",
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return ".env"  # fallback，让 pydantic 报原始错误

# 是否处于测试模式
_IS_TEST = os.getenv("MCP_DEMO_TEST_MODE", "").strip() in ("1", "true", "True")


class Settings(BaseSettings):
    """全局配置"""
    model_config = SettingsConfigDict(
        env_file=_find_env_file(),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM 配置：测试模式下给占位默认值，生产模式下必填
    deepseek_api_key: str = Field(
        default="sk-test-placeholder" if _IS_TEST else ...,
        description="DeepSeek API Key"
    )
    deepseek_base_url: str = Field(default="https://api.deepseek.com")
    deepseek_model: str = Field(default="deepseek-chat")

    # MCP 配置
    mcp_streamable_url: str = Field(default="http://127.0.0.1:8002/mcp")

    # Agent 配置
    max_agent_steps: int = Field(default=10, ge=1, le=50)

    @field_validator("deepseek_api_key")
    @classmethod
    def validate_key(cls, v: str) -> str:
        # 测试模式的占位值直接放行
        if _IS_TEST and v == "sk-test-placeholder":
            return v
        if not v or v.startswith("sk-placeholder"):
            raise ValueError("DEEPSEEK_API_KEY 未配置")
        if not v.startswith("sk-"):
            raise ValueError("API Key 应以 'sk-' 开头")
        return v


settings = Settings()