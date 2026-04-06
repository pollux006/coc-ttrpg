"""Abstract base class for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import AsyncGenerator


class ProviderModelNotFoundError(Exception):
    """Raised when a requested model is not available on the provider."""


class LLMProvider(ABC):
    """Unified interface that every LLM backend must implement."""

    @abstractmethod
    async def invoke(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict]:
        """Non-streaming completion.

        Returns:
            (response_text, usage_dict) where usage_dict has keys:
            input_tokens, output_tokens, cache_read_input_tokens,
            cache_creation_input_tokens.
        """

    @abstractmethod
    async def stream(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncGenerator[str, None]:
        """Streaming completion — yields text chunks.

        The provider must track usage internally and make it available
        after the generator is exhausted (via the ``last_usage`` attribute).
        """
        yield ""  # pragma: no cover

    @abstractmethod
    async def invoke_with_tools(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[list[dict], dict]:
        """Completion with tool/function calling.

        Returns:
            (content_blocks, usage_dict) — content_blocks is a list of
            {"type": "text", "text": "..."} and/or
            {"type": "tool_use", "id": ..., "name": ..., "input": ...} dicts.
        """

    # Providers store the usage from the last ``stream()`` call here so
    # callers can record it after the generator finishes.
    last_usage: dict = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_read_input_tokens": 0,
        "cache_creation_input_tokens": 0,
    }
