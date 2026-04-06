"""LLM Router — resolves which provider an agent should use, based on config."""

from __future__ import annotations

import logging
from typing import Optional

from .base import LLMProvider

logger = logging.getLogger(__name__)


class LLMRouter:
    """Singleton that holds provider instances and routes agent requests.

    Providers are lazy-initialized: they are only created when first
    requested, so unused providers (e.g. Anthropic when only using a
    local LLM) never require credentials.
    """

    _instance: Optional[LLMRouter] = None

    def __init__(self) -> None:
        self._providers: dict[str, LLMProvider] = {}
        self._provider_configs: dict[str, object] = {}
        self._settings: object = None
        self._default_provider_name: str = "claude"
        self._agent_routing: dict[str, str] = {}

    @classmethod
    def instance(cls) -> LLMRouter:
        if cls._instance is None:
            cls._instance = cls()
            cls._instance._init_from_config()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        """Clear singleton — used by tests or config reload."""
        cls._instance = None

    def _init_from_config(self) -> None:
        from ..config import get_settings

        settings = get_settings()
        self._settings = settings
        providers_cfg = getattr(settings, "providers", None)

        if providers_cfg is None:
            # No providers section — will lazy-build legacy Anthropic on demand
            return

        # Store configs for lazy building — don't create providers yet
        for name, pcfg in providers_cfg.providers.items():
            self._provider_configs[name] = pcfg
            logger.info("LLM provider configured: %s (%s)", name, pcfg.type)

        if providers_cfg.routing:
            self._default_provider_name = providers_cfg.routing.default
            self._agent_routing = dict(providers_cfg.routing.agents)

    def _get_or_build(self, provider_name: str) -> Optional[LLMProvider]:
        """Return a cached provider or build it on first access."""
        if provider_name in self._providers:
            return self._providers[provider_name]

        # Try building from stored config
        pcfg = self._provider_configs.get(provider_name)
        if pcfg is not None:
            provider = _build_provider(pcfg, self._settings)
            self._providers[provider_name] = provider
            return provider

        # Legacy fallback: build Anthropic if requested as "claude"
        if provider_name == "claude" and not self._provider_configs:
            from .anthropic_provider import AnthropicProvider

            key = self._settings.effective_anthropic_api_key()
            provider = AnthropicProvider(api_key=key)
            self._providers["claude"] = provider
            return provider

        return None

    def get_provider(self, agent_name: str = "") -> LLMProvider:
        """Return the provider assigned to *agent_name*, or the default."""
        provider_name = self._agent_routing.get(agent_name, self._default_provider_name)
        provider = self._get_or_build(provider_name)
        if provider is None:
            provider = self._get_or_build(self._default_provider_name)
        if provider is None:
            raise RuntimeError(
                f"No LLM provider found for agent={agent_name!r}, "
                f"provider={provider_name!r}. Check config/app.yaml providers section."
            )
        return provider

    def register_provider(self, name: str, provider: LLMProvider) -> None:
        """Programmatically register a provider (useful for tests)."""
        self._providers[name] = provider


def _build_provider(pcfg, settings) -> LLMProvider:
    """Construct an LLMProvider instance from a ProviderConfig."""
    if pcfg.type == "anthropic":
        from .anthropic_provider import AnthropicProvider

        api_key = pcfg.api_key or settings.effective_anthropic_api_key()
        return AnthropicProvider(api_key=api_key)

    if pcfg.type == "openai_compatible":
        from .openai_provider import OpenAICompatibleProvider

        return OpenAICompatibleProvider(
            base_url=pcfg.base_url,
            api_key=pcfg.api_key,
            default_model=pcfg.default_model,
        )

    raise ValueError(f"Unknown LLM provider type: {pcfg.type!r}")
