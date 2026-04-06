"""Anthropic Claude provider — wraps the ``anthropic`` Python SDK."""

from __future__ import annotations

from typing import AsyncGenerator, Optional

import anthropic

from .base import LLMProvider, ProviderModelNotFoundError


class AnthropicProvider(LLMProvider):
    """LLMProvider backed by the Anthropic Messages API."""

    def __init__(self, api_key: Optional[str] = None) -> None:
        self._client = anthropic.AsyncAnthropic(api_key=api_key)
        self.last_usage: dict = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }

    # -- helpers --------------------------------------------------------

    @staticmethod
    def _extract_usage(usage: object) -> dict:
        return {
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
        }

    # -- public API -----------------------------------------------------

    async def invoke(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict]:
        try:
            response = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            )
        except anthropic.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

        text = "".join(b.text for b in response.content if b.type == "text")
        usage = self._extract_usage(response.usage)
        self.last_usage = usage
        return text, usage

    async def stream(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> AsyncGenerator[str, None]:
        try:
            async with self._client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                temperature=temperature,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

                final = await stream.get_final_message()
                self.last_usage = self._extract_usage(final.usage)
        except anthropic.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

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
        try:
            response = await self._client.messages.create(
                model=model,
                max_tokens=max_tokens,
                system=system,
                messages=messages,
                tools=tools,
                temperature=temperature,
            )
        except anthropic.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

        usage = self._extract_usage(response.usage)
        self.last_usage = usage

        blocks: list[dict] = []
        for block in response.content:
            if block.type == "text":
                blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                blocks.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })
        return blocks, usage
