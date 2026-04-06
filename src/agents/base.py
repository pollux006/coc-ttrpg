"""基础Agent类

所有Agent的父类，封装LLM API调用、流式输出、Token追踪。
通过 LLMRouter 支持 Anthropic、OpenAI 兼容（vLLM / Ollama）等多后端。
"""

from __future__ import annotations

import os
from typing import AsyncGenerator, Optional

from ..config import get_settings
from ..llm.router import LLMRouter
from ..middleware.token_tracker import TokenTracker


class BaseAgent:
    """Agent基类

    提供：
    - 通过 LLMRouter 自动选择 LLM 后端
    - 流式和非流式调用
    - Token用量自动记录
    - 系统提示词管理
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        token_tracker: Optional[TokenTracker] = None,
        model: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ):
        self.name = name
        self.system_prompt = system_prompt
        self.token_tracker = token_tracker
        _s = get_settings()
        self.model = (
            model
            or os.getenv("CLAUDE_MODEL")
            or _s.llm.default_model
        )
        self.max_tokens = (
            max_tokens if max_tokens is not None else _s.agents.base_default
        )

    def _get_provider(self):
        """获取当前Agent对应的LLM Provider"""
        return LLMRouter.instance().get_provider(self.name)

    async def invoke(
        self,
        messages: list[dict],
        temperature: float = 0.7,
    ) -> tuple[str, dict]:
        """非流式调用LLM API

        Args:
            messages: 消息列表 [{"role": "user", "content": "..."}]
            temperature: 温度参数

        Returns:
            (响应文本, usage字典)
        """
        provider = self._get_provider()
        text, usage = await provider.invoke(
            system=self.system_prompt,
            messages=messages,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )

        if self.token_tracker:
            self.token_tracker.record(self.name, usage, self.model)

        return text, usage

    async def stream(
        self,
        messages: list[dict],
        temperature: float = 0.7,
    ) -> AsyncGenerator[str, None]:
        """流式调用LLM API

        逐个token产出文本，结束后自动记录用量。

        Args:
            messages: 消息列表
            temperature: 温度参数

        Yields:
            文本片段
        """
        provider = self._get_provider()

        async for chunk in provider.stream(
            system=self.system_prompt,
            messages=messages,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
        ):
            yield chunk

        if self.token_tracker:
            self.token_tracker.record(self.name, provider.last_usage, self.model)

    async def invoke_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.7,
    ) -> tuple[list[dict], dict]:
        """带工具调用的LLM API调用

        用于需要结构化输出的场景（如技能鉴定结果）。

        Args:
            messages: 消息列表
            tools: 工具定义列表
            temperature: 温度参数

        Returns:
            (content_blocks, usage字典)
        """
        provider = self._get_provider()
        blocks, usage = await provider.invoke_with_tools(
            system=self.system_prompt,
            messages=messages,
            tools=tools,
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=temperature,
        )

        if self.token_tracker:
            self.token_tracker.record(self.name, usage, self.model)

        return blocks, usage
