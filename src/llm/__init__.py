"""LLM provider abstraction layer.

Allows switching between Anthropic, OpenAI-compatible (vLLM, Ollama, etc.),
or any future backend without touching agent or game logic.
"""

from .base import LLMProvider, ProviderModelNotFoundError
from .router import LLMRouter

__all__ = ["LLMProvider", "LLMRouter", "ProviderModelNotFoundError"]
