"""
pytest 共享 fixtures
"""
import pytest
from unittest.mock import MagicMock
import sys
from pathlib import Path

# 把项目根目录加入 Python 搜索路径
sys.path.insert(0, str(Path(__file__).parent))


@pytest.fixture
def mock_tool_add():
    tool = MagicMock()
    tool.name = "add"
    tool.description = "两个数字相加"
    tool.inputSchema = {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
    }
    return tool


@pytest.fixture
def mock_tool_hello():
    tool = MagicMock()
    tool.name = "hello_sse"
    tool.description = "向某人发送问候"
    tool.inputSchema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
    }
    return tool
