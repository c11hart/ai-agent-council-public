from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AuthMode(str, Enum):
    """How a provider credential was obtained."""

    OAUTH = "oauth"
    API_KEY = "api_key"
    SESSION = "session"  # reserved for future browser/subscription session plugins


@dataclass
class ProviderCredential:
    provider: str
    mode: AuthMode
    # Opaque payload — API key string, OAuth tokens, or session material
    secret: str
    metadata: dict[str, Any] = field(default_factory=dict)
    label: str = ""

    @property
    def connected(self) -> bool:
        return bool(self.secret)


class AuthAdapter(ABC):
    """Pluggable auth strategy for a provider."""

    provider: str
    display_name: str
    # Modes this adapter can actually complete today
    supported_modes: list[AuthMode]
    # Preferred mode for "Connect" UX
    preferred_mode: AuthMode
    # Honest capability note shown in the UI
    auth_note: str
    # Subscription-mode (local CLI reuse) note; empty when unsupported
    cli_note: str = ""

    @abstractmethod
    def start_oauth(self) -> dict[str, str] | None:
        """Return {authorization_url, state} or None if OAuth unavailable."""

    @abstractmethod
    async def finish_oauth(self, code: str, state: str) -> ProviderCredential: ...

    @abstractmethod
    def from_api_key(self, api_key: str, label: str = "") -> ProviderCredential: ...

    def supports_oauth(self) -> bool:
        return AuthMode.OAUTH in self.supported_modes

    def invalidate_oauth(self) -> None:
        """Cancel pending sign-ins after an explicit connection change."""
        return None
