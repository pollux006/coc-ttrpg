"""OpenAI-compatible provider — works with vLLM, LM Studio, Ollama, etc."""

from __future__ import annotations

import json
import logging
import uuid
from typing import AsyncGenerator, Optional

import re

from .base import LLMProvider, ProviderModelNotFoundError

logger = logging.getLogger(__name__)

# Matches <think>...</think> blocks produced by reasoning models (Qwen3, etc.)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>\s*", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove reasoning/thinking blocks from model output."""
    return _THINK_RE.sub("", text).lstrip()


def _anthropic_tools_to_openai(tools: list[dict]) -> list[dict]:
    """Convert Anthropic-style tool definitions to OpenAI function-calling format."""
    out: list[dict] = []
    for t in tools:
        out.append({
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t.get("input_schema", {}),
            },
        })
    return out


class OpenAICompatibleProvider(LLMProvider):
    """LLMProvider for any server that exposes the OpenAI ``/v1/chat/completions`` API."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: Optional[str] = None,
        default_model: Optional[str] = None,
    ) -> None:
        try:
            import openai  # noqa: F811
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for the OpenAI-compatible provider. "
                "Install it with: pip install -e '.[local]'"
            ) from exc

        effective_key = api_key if api_key and api_key.lower() != "none" else "no-key"
        self._client = openai.AsyncOpenAI(base_url=base_url, api_key=effective_key)
        self._default_model = default_model
        self.last_usage: dict = {
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }

    def _resolve_model(self, model: str) -> str:
        return self._default_model or model

    @staticmethod
    def _extract_usage(usage: object | None) -> dict:
        if usage is None:
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
            }
        return {
            "input_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        }

    def _build_messages(self, system: str, messages: list[dict]) -> list[dict]:
        """Prepend system message in OpenAI format."""
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        out.extend(messages)
        return out

    async def invoke(
        self,
        *,
        system: str,
        messages: list[dict],
        model: str,
        max_tokens: int,
        temperature: float,
    ) -> tuple[str, dict]:
        import openai

        try:
            response = await self._client.chat.completions.create(
                model=self._resolve_model(model),
                messages=self._build_messages(system, messages),
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except openai.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

        text = _strip_think(response.choices[0].message.content or "")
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
        import openai

        try:
            stream = await self._client.chat.completions.create(
                model=self._resolve_model(model),
                messages=self._build_messages(system, messages),
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True,
                stream_options={"include_usage": True},
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except openai.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

        # Buffer chunks until </think> is found (reasoning models),
        # then start yielding content. Non-reasoning models yield immediately.
        in_think = False
        buf = ""

        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                token = chunk.choices[0].delta.content

                if not in_think and "<think>" in (buf + token):
                    in_think = True
                    # Keep any text before <think>
                    before = (buf + token).split("<think>", 1)[0]
                    if before.strip():
                        yield before
                    buf = ""
                    continue

                if in_think:
                    buf += token
                    if "</think>" in buf:
                        in_think = False
                        # Discard everything up to </think>
                        after = buf.split("</think>", 1)[1]
                        buf = ""
                        if after.strip():
                            yield after
                    continue

                yield token

            # The final chunk with usage info has no choices
            if chunk.usage:
                self.last_usage = self._extract_usage(chunk.usage)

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
        import openai

        openai_tools = _anthropic_tools_to_openai(tools)
        try:
            response = await self._client.chat.completions.create(
                model=self._resolve_model(model),
                messages=self._build_messages(system, messages),
                max_tokens=max_tokens,
                temperature=temperature,
                tools=openai_tools if openai_tools else None,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except openai.NotFoundError as exc:
            raise ProviderModelNotFoundError(str(exc)) from exc

        usage = self._extract_usage(response.usage)
        self.last_usage = usage

        choice = response.choices[0]
        blocks: list[dict] = []

        if choice.message.content:
            cleaned = _strip_think(choice.message.content)
            if cleaned:
                blocks.append({"type": "text", "text": cleaned})

        if choice.message.tool_calls:
            for tc in choice.message.tool_calls:
                args = tc.function.arguments
                try:
                    parsed = json.loads(args)
                except (json.JSONDecodeError, TypeError):
                    parsed = {"raw": args}
                blocks.append({
                    "type": "tool_use",
                    "id": tc.id or str(uuid.uuid4()),
                    "name": tc.function.name,
                    "input": parsed,
                })

        return blocks, usage
