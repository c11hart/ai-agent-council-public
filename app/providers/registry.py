from __future__ import annotations

from app.auth.vault import CredentialVault
from app.providers import LLMProvider
from app.providers.anthropic_provider import AnthropicProvider
from app.providers.google_provider import GoogleProvider
from app.providers.grok_provider import GrokProvider
from app.providers.openai_provider import OpenAIProvider


def build_providers(vault: CredentialVault | None = None) -> dict[str, LLMProvider]:
    providers: list[LLMProvider] = [
        OpenAIProvider(),
        AnthropicProvider(),
        GoogleProvider(vault),
        GrokProvider(),
    ]
    return {p.id: p for p in providers}
