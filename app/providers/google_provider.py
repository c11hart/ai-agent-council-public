from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from urllib.parse import quote

import httpx
from google import genai
from google.genai import types

from app.auth import AuthMode, ProviderCredential
from app.auth.vault import CredentialVault
from app.config import get_settings
from app.model_catalog import PROVIDER_DEFAULTS
from app.providers import (
    CouncilMessage,
    InferenceUsage,
    LLMProvider,
    ProviderReply,
    redact,
)
from app.providers.cli_runner import (
    cli_supports,
    render_cli_messages,
    resolve_cli,
    run_cli,
)
from app.providers.retry import with_backoff

# Carbon and the older Gemini 3 seats cap thinking at high.
_XHIGH_MODELS = frozenset({"gemini-4-neon", "gemini-4-hydrogen"})
_EFFORT_MAP = {"low": "low", "medium": "medium", "high": "high", "max": "high"}

BASE_URL = "https://generativelanguage.googleapis.com"

# Keep the app's default consistent even on Carbon, which defaults to medium.
DEFAULT_THINKING_LEVEL = "high"


def _generation_config(model: str, effort: str | None) -> dict[str, dict[str, str]]:
    level = _EFFORT_MAP[effort] if effort else DEFAULT_THINKING_LEVEL
    if effort == "max" and model in _XHIGH_MODELS:
        level = "xhigh"
    return {"thinkingConfig": {"thinkingLevel": level}}


def _cache_control(model: str) -> dict[str, dict[str, str]]:
    """Turn off Gemini 4 cache writes, on by default for long prompts.

    Google bills them at 1.25x the input rate from January 12, 2027, which most
    council prompts, sent once, never earn back. Earlier models write for free.
    """
    return {"cacheControl": {"mode": "OFF"}} if model.startswith("gemini-4") else {}


def validate_antigravity(binary: str) -> None:
    if not cli_supports(binary, "--disable-slash-commands"):
        raise RuntimeError(
            "This Antigravity CLI lacks --disable-slash-commands; update agy before using subscription mode, or connect a Google API key."
        )


class _MissingGoogleModel(httpx.HTTPStatusError):
    code = "model_not_found"


def _oauth_error(response: httpx.Response) -> str | None:
    """The `error` code of a failed OAuth token request, such as invalid_grant."""
    try:
        error = response.json().get("error")
    except (ValueError, AttributeError):
        return None
    return error if isinstance(error, str) else None


def _raise_google_error(
    response: httpx.Response, credential: ProviderCredential
) -> None:
    """Raise Google's own explanation. `credential` is the one the request used:
    after a token refresh, callers further up know only the older tokens."""
    if response.is_error:
        status = None
        try:
            data = response.json()
            error = data.get("error", {})
            if isinstance(error, dict):
                detail = error.get("message")
                status = error.get("status")
            else:
                # OAuth endpoints send a code and a separate description.
                described = data.get("error_description")
                detail = f"{error}: {described}" if described else str(error)
        except (ValueError, AttributeError):
            detail = response.text
        error_type = httpx.HTTPStatusError
        if (
            response.status_code == 404
            and status == "NOT_FOUND"
            and response.request.url.path.endswith(":generateContent")
        ):
            error_type = _MissingGoogleModel
        text = redact(str(detail or response.reason_phrase), credential)[:600]
        if (
            response.status_code == 401
            and credential.mode == AuthMode.OAUTH
            and response.request.url.path.endswith(":generateContent")
        ):
            text += " Reconnect Google in Connections."
        raise error_type(
            f"Google HTTP {response.status_code}: {text}",
            request=response.request,
            response=response,
        )


def _finish_details(finish: object, block: object) -> tuple[bool, str | None]:
    reason = str(getattr(finish, "value", finish) or "")
    blocked = str(getattr(block, "value", block) or "")
    if blocked and blocked not in {
        "BLOCK_REASON_UNSPECIFIED",
        "BLOCKED_REASON_UNSPECIFIED",
        "0",
    }:
        return False, f"Google blocked the prompt ({blocked})."
    if reason and reason not in {
        "STOP",
        "MAX_TOKENS",
        "FINISH_REASON_UNSPECIFIED",
        "0",
    }:
        return False, f"Google stopped the answer ({reason})."
    return reason == "MAX_TOKENS", None


class GoogleProvider(LLMProvider):
    id = "google"
    display_name = "Google"
    default_model = PROVIDER_DEFAULTS[id]

    def __init__(self, vault: CredentialVault | None = None) -> None:
        self.default_model = get_settings().google_model
        self._vault = vault
        self._refresh_lock = asyncio.Lock()

    async def _oauth_credential(
        self, credential: ProviderCredential
    ) -> ProviderCredential:
        # One Google connection per app. Serialize token refresh across seats,
        # runs and preflights, but let their inference requests run in parallel.
        version = self._vault.connection_version(self.id) if self._vault else None
        async with self._refresh_lock:
            if self._vault is not None:
                current = self._vault.get(self.id)
                if (
                    not current
                    or current.mode != AuthMode.OAUTH
                    or version != self._vault.connection_version(self.id)
                ):
                    raise RuntimeError(
                        "Google connection changed before token refresh."
                    )
                credential = current
            updated = await self._refresh_if_needed(credential, version)
            if self._vault and version != self._vault.connection_version(self.id):
                raise RuntimeError("Google connection changed during token refresh.")
            return updated

    async def _refresh_if_needed(
        self, credential: ProviderCredential, version: int | None
    ) -> ProviderCredential:
        meta = credential.metadata
        access = meta.get("access_token")
        expiry = float(meta.get("expiry") or 0)
        if access and time.time() < expiry - 60:
            return credential

        refresh = meta.get("refresh_token")
        settings = get_settings()
        if not (
            settings.google_client_id and settings.google_client_secret and refresh
        ):
            raise RuntimeError("Google OAuth tokens missing; reconnect Google.")

        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        ) as client:
            resp = await client.post(
                "https://oauth2.googleapis.com/token",
                data={
                    "client_id": settings.google_client_id,
                    "client_secret": settings.google_client_secret,
                    "refresh_token": refresh,
                    "grant_type": "refresh_token",
                },
            )
            if resp.is_error and _oauth_error(resp) == "invalid_grant":
                raise RuntimeError(
                    "Google sign-in expired or was revoked; reconnect Google in Connections."
                )
            _raise_google_error(resp, credential)
            data = resp.json()
            updated_refresh = data.get("refresh_token") or refresh
            updated = replace(
                credential,
                secret=updated_refresh,
                metadata={
                    **meta,
                    "access_token": data["access_token"],
                    "expiry": time.time() + int(data.get("expires_in") or 3600),
                    "refresh_token": updated_refresh,
                },
            )
            # Save a rotated refresh token before the next await, including
            # client cleanup. A cancelled inference must not lose it.
            if self._vault is not None:
                if (
                    version != self._vault.connection_version(self.id)
                    or not self._vault.save_if_unchanged(updated, credential)
                ):
                    raise RuntimeError(
                        "Google connection changed during token refresh."
                    )
            else:
                # A standalone adapter has no vault. Its caller owns the credential.
                credential.secret = updated.secret
                credential.metadata = updated.metadata
            return updated

    async def _complete_with_oauth(
        self,
        *,
        credential: ProviderCredential,
        model: str,
        system: str,
        messages: list[CouncilMessage],
        usage_state: InferenceUsage,
        effort: str | None = None,
    ) -> tuple[str, dict, int, int]:
        credential = await self._oauth_credential(credential)
        access_token = credential.metadata["access_token"]
        settings = get_settings()
        quota_project = (
            settings.google_cloud_project.strip()
            or credential.metadata.get("quota_project")
        )
        if not quota_project:
            raise RuntimeError(
                "GOOGLE_CLOUD_PROJECT is required for Gemini OAuth quota and billing."
            )

        contents = [
            {
                "role": "user" if message.role == "user" else "model",
                "parts": [{"text": message.content}],
            }
            for message in messages
            if message.role != "system"
        ]
        if not contents:
            contents = [{"role": "user", "parts": [{"text": ""}]}]

        payload: dict = {
            "contents": contents,
            "generationConfig": _generation_config(model, effort),
            **_cache_control(model),
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}

        url = f"{BASE_URL}/v1beta/models/{quote(model, safe='')}:generateContent"
        async with httpx.AsyncClient(
            timeout=settings.request_timeout_seconds
        ) as client:

            async def _post() -> dict:
                usage_state.started = True
                response = await client.post(
                    url,
                    headers={
                        "Authorization": f"Bearer {access_token}",
                        "Content-Type": "application/json",
                        "x-goog-user-project": quota_project,
                    },
                    json=payload,
                )
                _raise_google_error(response, credential)
                usage_state.response_received = True
                data = response.json()
                usage = data.get("usageMetadata") or {}
                usage_state.record(
                    int(usage.get("promptTokenCount") or 0),
                    int(usage.get("candidatesTokenCount") or 0)
                    + int(usage.get("thoughtsTokenCount") or 0),
                    data.get("modelVersion") or model,
                    final=bool(usage),
                )
                return data

            data = await with_backoff(
                _post, timeout_seconds=settings.request_timeout_seconds
            )

        parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get(
            "parts"
        ) or []
        content = "\n".join(
            part["text"]
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
        usage = data.get("usageMetadata") or {}
        # Thinking tokens are billed at the output rate.
        in_tok = int(usage.get("promptTokenCount") or 0)
        out_tok = int(usage.get("candidatesTokenCount") or 0) + int(
            usage.get("thoughtsTokenCount") or 0
        )
        return (
            content,
            {
                "model_version": data.get("modelVersion"),
                "response_id": data.get("responseId"),
                "finish_reason": (data.get("candidates") or [{}])[0].get(
                    "finishReason"
                ),
                "block_reason": (data.get("promptFeedback") or {}).get("blockReason"),
            },
            in_tok,
            out_tok,
        )

    async def complete(
        self,
        messages: list[CouncilMessage],
        *,
        credential: ProviderCredential,
        model: str | None = None,
        effort: str | None = None,
    ) -> ProviderReply:
        model_name = model or self.default_model
        started = time.perf_counter()
        in_tok = out_tok = 0
        usage_state = InferenceUsage()
        try:
            system = "\n\n".join(m.content for m in messages if m.role == "system")

            if credential.mode == AuthMode.SESSION:
                # agy can write inside its workspace even in plan mode. run_cli
                # gives every invocation an isolated disposable directory. Its
                # print interface still requires argv; local process observers
                # may see the prompt. Reject large prompts before the OS E2BIG.
                settings = get_settings()
                binary = resolve_cli(settings.antigravity_cli)
                await asyncio.to_thread(validate_antigravity, binary)
                prompt = render_cli_messages(messages, effort or DEFAULT_THINKING_LEVEL)
                if len(prompt.encode("utf-8")) > 100 * 1024:
                    raise RuntimeError(
                        "Antigravity's argv prompt exceeds the safe 100 KiB limit; shorten the question/debate or use Google API/OAuth mode."
                    )
                argv = [
                    binary,
                    "--print",
                    prompt,
                    "--mode",
                    "plan",
                    "--sandbox",
                    "--disable-slash-commands",
                ]
                # agy's model catalog differs from the API; only pin a model
                # when one is configured (see `agy models` after signing in).
                if settings.google_cli_model:
                    argv += ["--model", settings.google_cli_model]
                out = await run_cli(
                    argv,
                    stdin_text="",
                    timeout=settings.request_timeout_seconds,
                )
                content = out.strip()
                if not content:
                    raise RuntimeError(
                        "Antigravity CLI produced no output — run `agy` once to "
                        "sign in with Google, then retry."
                    )
                return ProviderReply(
                    provider=self.id,
                    model=settings.google_cli_model or "agy-default",
                    content=content,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    billing="subscription",
                    raw={
                        "cli": "agy",
                        "requested_model": model_name,
                        "warnings": [
                            "Antigravity has no native effort flag; effort was supplied as prompt guidance."
                        ]
                        + (
                            []
                            if settings.google_cli_model
                            else [
                                "Antigravity selected its default model; the API seat name is not the served model."
                            ]
                        ),
                    },
                )

            in_tok = out_tok = 0
            if credential.mode == AuthMode.OAUTH:
                content, raw, in_tok, out_tok = await self._complete_with_oauth(
                    credential=credential,
                    model=model_name,
                    system=system,
                    messages=messages,
                    usage_state=usage_state,
                    effort=effort,
                )
            else:
                contents: list[types.Content] = []
                for m in messages:
                    if m.role == "system":
                        continue
                    role = "user" if m.role == "user" else "model"
                    contents.append(
                        types.Content(
                            role=role, parts=[types.Part.from_text(text=m.content)]
                        )
                    )
                if not contents:
                    contents = [
                        types.Content(
                            role="user", parts=[types.Part.from_text(text="")]
                        )
                    ]
                settings = get_settings()
                # Explicit values stop the SDK from following an exported
                # GOOGLE_GEMINI_BASE_URL or GOOGLE_GENAI_USE_VERTEXAI, which
                # would send this key and the prompts somewhere else.
                client = genai.Client(
                    vertexai=False,
                    api_key=credential.secret,
                    http_options=types.HttpOptions(
                        base_url=f"{BASE_URL}/",
                        api_version="v1beta",
                        timeout=int(settings.request_timeout_seconds * 1000),
                    ),
                )
                # google-genai 2.x lacks the xhigh enum. Send the same
                # generateContent fields as OAuth via the SDK's extra_body.
                config = types.GenerateContentConfig(
                    system_instruction=system or None,
                    http_options=types.HttpOptions(
                        extra_body={
                            "generationConfig": _generation_config(model_name, effort),
                            **_cache_control(model_name),
                        }
                    ),
                )
                try:
                    usage_state.started = True
                    resp = await with_backoff(
                        lambda: client.aio.models.generate_content(
                            model=model_name,
                            contents=contents,
                            config=config,
                        ),
                        timeout_seconds=settings.request_timeout_seconds,
                    )
                    usage_state.response_received = True
                    meta = getattr(resp, "usage_metadata", None)
                    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                    out_tok = int(
                        getattr(meta, "candidates_token_count", 0) or 0
                    ) + int(getattr(meta, "thoughts_token_count", 0) or 0)
                    usage_state.record(
                        in_tok,
                        out_tok,
                        getattr(resp, "model_version", None) or model_name,
                        final=meta is not None,
                    )
                finally:
                    await client.aio.aclose()
                    await asyncio.to_thread(client.close)
                content = (getattr(resp, "text", None) or "").strip()
                meta = getattr(resp, "usage_metadata", None)
                in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
                out_tok = int(getattr(meta, "candidates_token_count", 0) or 0) + int(
                    getattr(meta, "thoughts_token_count", 0) or 0
                )
                candidates = getattr(resp, "candidates", None) or []
                raw = {
                    "finish_reason": getattr(candidates[0], "finish_reason", None)
                    if candidates
                    else None,
                    "block_reason": getattr(
                        getattr(resp, "prompt_feedback", None), "block_reason", None
                    ),
                    "model_version": getattr(resp, "model_version", None),
                }
            truncated, error = _finish_details(
                raw.get("finish_reason"), raw.get("block_reason")
            )
            if error:
                raise RuntimeError(error)
            if not content:
                raise RuntimeError(
                    "Google hit the output-token limit before any text."
                    if truncated
                    else "Google returned no text response."
                )
            if truncated:
                content += "\n\n_[truncated: hit the output-token limit]_"
            return ProviderReply(
                provider=self.id,
                model=usage_state.model or model_name,
                content=content,
                latency_ms=int((time.perf_counter() - started) * 1000),
                input_tokens=in_tok,
                output_tokens=out_tok,
                raw=raw,
                truncated=truncated,
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderReply(
                provider=self.id,
                model=usage_state.model or model_name,
                content="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=redact(str(exc), credential) or "Google request timed out.",
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                billing="subscription"
                if credential.mode == AuthMode.SESSION
                else "api",
                raw=usage_state.error_details(exc),
            )
