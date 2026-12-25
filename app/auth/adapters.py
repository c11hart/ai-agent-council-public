from __future__ import annotations

import re
import secrets
import time
from collections import OrderedDict
from typing import Any, ClassVar
from urllib.parse import urlencode

import httpx

from app.auth import AuthAdapter, AuthMode, ProviderCredential
from app.config import get_settings

# Official scopes used by the Gemini Developer API OAuth quickstart.
GOOGLE_SCOPES = [
    "openid",
    "email",
    "profile",
    "https://www.googleapis.com/auth/generative-language.retriever",
    "https://www.googleapis.com/auth/cloud-platform",
]


class OAuthError(ValueError):
    """A failed sign-in. The page shows its own text for `code`: the redirect
    back to it is an address anyone can write, so it carries no message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _clean_api_key(value: str) -> str:
    """A key as it must appear in an HTTP header.

    A key copied from a web page can bring along a line break, a space or a
    lookalike character. HTTP clients refuse to send it, with an error that
    quotes the whole header. The message never repeats the value.
    """
    value = value.strip()
    if not value:
        raise ValueError("API key cannot be blank")
    if not re.fullmatch(r"[!-~]+", value):
        raise ValueError(
            "This API key contains a space, a line break or a character that keys never use. Copy it again from the provider."
        )
    return value


def _token_error(response: httpx.Response) -> str:
    """Google's own reason for refusing a token request, short and printable."""
    try:
        data = response.json()
    except ValueError:
        data = None
    parts = (
        [data.get(name) for name in ("error", "error_description")]
        if isinstance(data, dict)
        else []
    )
    text = ": ".join(part for part in parts if isinstance(part, str))
    text = "".join(char if char.isprintable() else " " for char in text)[:300]
    return f"HTTP {response.status_code}" + (f" ({text})" if text.strip() else "")


async def _account_email(client: httpx.AsyncClient, access_token: str) -> str:
    """The address shown on the connection. The sign-in works without it."""
    try:
        response = await client.get(
            "https://www.googleapis.com/oauth2/v3/userinfo",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        email = response.json().get("email") if response.status_code == 200 else ""
    except (httpx.HTTPError, ValueError, AttributeError):
        return ""
    return email if isinstance(email, str) else ""


class GoogleOAuthAdapter(AuthAdapter):
    provider = "google"
    display_name = "Google (Gemini)"
    supported_modes: ClassVar[list[AuthMode]] = [
        AuthMode.OAUTH,
        AuthMode.API_KEY,
        AuthMode.SESSION,
    ]
    preferred_mode = AuthMode.OAUTH
    # Google retired the individual Gemini CLI login (2026-06-18) in favor of
    # the Antigravity CLI, so subscription mode reuses that instead.
    cli_note = (
        "Subscription mode reuses Google's Antigravity CLI (`agy`) — run `agy` "
        "once to sign in. It runs in a private disposable workspace; its model catalog "
        "differs from the API (set GOOGLE_CLI_MODEL after `agy models`)."
    )
    auth_note = (
        "Google OAuth avoids a long-lived API key, but it uses a Google Cloud project "
        "for quota/billing; it does not consume a Gemini consumer subscription. "
        "A Google AI Studio authorization key is also supported."
    )

    def __init__(self) -> None:
        self._pending: OrderedDict[str, float] = OrderedDict()
        self._connection_generation = 0

    def invalidate_oauth(self) -> None:
        # Clearing states stops unused flows; the generation also stops code
        # exchanges that already consumed their state before a connection change.
        self._connection_generation += 1
        self._pending.clear()

    def _configured(self) -> bool:
        s = get_settings()
        return bool(
            s.google_client_id and s.google_client_secret and s.google_cloud_project
        )

    def start_oauth(self) -> dict[str, str] | None:
        if not self._configured():
            return None
        s = get_settings()
        now = time.monotonic()
        while self._pending:
            oldest = next(iter(self._pending.values()))
            if (
                now - oldest <= s.google_oauth_state_ttl_seconds
                and len(self._pending) < s.google_oauth_max_pending
            ):
                break
            self._pending.popitem(last=False)
        state = secrets.token_urlsafe(24)
        self._pending[state] = now
        params = {
            "client_id": s.google_client_id,
            "redirect_uri": s.google_redirect_uri,
            "response_type": "code",
            "scope": " ".join(GOOGLE_SCOPES),
            "access_type": "offline",
            "include_granted_scopes": "true",
            "prompt": "consent",
            "state": state,
        }
        url = "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)
        return {"authorization_url": url, "state": state}

    async def finish_oauth(self, code: str, state: str) -> ProviderCredential:
        created_at = self._pending.pop(state, None)
        s = get_settings()
        if (
            created_at is None
            or time.monotonic() - created_at > s.google_oauth_state_ttl_seconds
        ):
            raise OAuthError("expired", "Invalid or expired OAuth state")
        generation = self._connection_generation
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                token_resp = await client.post(
                    "https://oauth2.googleapis.com/token",
                    data={
                        "code": code,
                        "client_id": s.google_client_id,
                        "client_secret": s.google_client_secret,
                        "redirect_uri": s.google_redirect_uri,
                        "grant_type": "authorization_code",
                    },
                )
            except httpx.HTTPError as exc:
                raise OAuthError(
                    "unreachable", f"Google did not answer: {type(exc).__name__}"
                ) from exc
            if token_resp.is_error:
                raise OAuthError(
                    "rejected", f"Google refused it: {_token_error(token_resp)}"
                )
            try:
                tokens: Any = token_resp.json()
            except ValueError:
                tokens = None
            # Store refresh token as primary secret when present; fall back to access token.
            secret = (
                tokens.get("refresh_token") or tokens.get("access_token")
                if isinstance(tokens, dict)
                else None
            )
            if not secret:
                raise OAuthError(
                    "rejected", "Google OAuth did not return usable tokens"
                )
            access_token = tokens.get("access_token")
            email = await _account_email(client, access_token) if access_token else ""

        if generation != self._connection_generation:
            raise OAuthError(
                "changed",
                "The Google connection changed during sign-in. Start Google sign-in again.",
            )

        return ProviderCredential(
            provider=self.provider,
            mode=AuthMode.OAUTH,
            secret=secret,
            label=email or "Google account",
            metadata={
                "access_token": tokens.get("access_token"),
                "refresh_token": tokens.get("refresh_token"),
                "token_type": tokens.get("token_type"),
                "expiry": time.time() + int(tokens.get("expires_in") or 3600),
                "email": email,
                "scope": tokens.get("scope"),
                "quota_project": s.google_cloud_project,
            },
        )

    def from_api_key(self, api_key: str, label: str = "") -> ProviderCredential:
        return ProviderCredential(
            provider=self.provider,
            mode=AuthMode.API_KEY,
            secret=_clean_api_key(api_key),
            label=label.strip() or "Google AI Studio authorization key",
            metadata={},
        )


class ApiKeyOnlyAdapter(AuthAdapter):
    """
    API-key auth, optionally augmented with local subscription-CLI reuse
    (AuthMode.SESSION) where the vendor sanctions it.
    """

    supported_modes: ClassVar[list[AuthMode]] = [AuthMode.API_KEY]
    preferred_mode = AuthMode.API_KEY

    def __init__(
        self,
        provider: str,
        display_name: str,
        auth_note: str,
        cli_note: str = "",
    ) -> None:
        self.provider = provider
        self.display_name = display_name
        self.auth_note = auth_note
        self.cli_note = cli_note
        self.supported_modes = (
            [AuthMode.API_KEY, AuthMode.SESSION] if cli_note else [AuthMode.API_KEY]
        )

    def start_oauth(self) -> dict[str, str] | None:
        return None

    async def finish_oauth(self, code: str, state: str) -> ProviderCredential:
        raise NotImplementedError(f"{self.display_name} does not support OAuth yet")

    def from_api_key(self, api_key: str, label: str = "") -> ProviderCredential:
        return ProviderCredential(
            provider=self.provider,
            mode=AuthMode.API_KEY,
            secret=_clean_api_key(api_key),
            label=label.strip() or f"{self.display_name} API key",
            metadata={},
        )


def build_auth_adapters() -> dict[str, AuthAdapter]:
    return {
        "openai": ApiKeyOnlyAdapter(
            "openai",
            "OpenAI",
            "Direct API access uses an API key (ChatGPT Plus/Pro does not include "
            "API credits). Subscription mode uses the Codex CLI instead.",
            cli_note=(
                "Subscription mode reuses a local Codex CLI signed in with ChatGPT "
                "(run `codex login` once). Usage draws from the ChatGPT plan."
            ),
        ),
        "anthropic": ApiKeyOnlyAdapter(
            "anthropic",
            "Anthropic",
            "Direct API access uses a Console API key. Subscription mode uses the "
            "Claude Code CLI instead.",
            cli_note=(
                "Subscription mode reuses a local Claude Code login via `claude -p` "
                "— a sanctioned Agent SDK surface since May 2026; usage draws from "
                "the signed-in plan's limits."
            ),
        ),
        "google": GoogleOAuthAdapter(),
        "grok": ApiKeyOnlyAdapter(
            "grok",
            "Grok (xAI)",
            "The xAI inference API uses an API key. xAI has no official CLI or "
            "subscription path for third-party inference.",
        ),
    }
