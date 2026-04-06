"""默认关闭 Haiku 监督路由，避免 pytest 无 API 密钥时发起网络请求。
同时重置 LLMRouter 单例，确保测试之间不会泄漏配置。

生产环境由 config/app.yaml 开启；本地测试可设 KEEPER_SUPERVISOR_ENABLED=1 单独验证。
"""

import pytest

from src.config.settings import reset_settings
from src.llm.router import LLMRouter


@pytest.fixture(autouse=True)
def _disable_keeper_supervisor_for_tests(monkeypatch):
    monkeypatch.setenv("KEEPER_SUPERVISOR_ENABLED", "0")
    reset_settings()
    LLMRouter.reset()
    yield
    LLMRouter.reset()
    reset_settings()
