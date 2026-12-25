from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import unicodedata
from typing import Annotated, Any, Literal

import anyio
from fastapi import APIRouter, HTTPException, Path, Query, Request
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    RedirectResponse,
    StreamingResponse,
)
from pydantic import BaseModel, Field, field_validator

from app import db
from app.auth import AuthMode, ProviderCredential, launch
from app.auth.adapters import OAuthError
from app.auth.vault import VaultError
from app.config import get_settings
from app.council import CouncilOrchestrator
from app.model_catalog import MODELS
from app.providers import CouncilMessage
from app.providers.cli_runner import cli_supports, resolve_cli
from app.providers.google_provider import validate_antigravity
from app.providers.openai_provider import validated_codex_features
from app.serialization import safe_json

# Which settings field names the subscription-CLI binary for each provider.
CLI_SETTING_BY_PROVIDER = {
    "anthropic": "claude_cli",
    "openai": "codex_cli",
    "google": "antigravity_cli",
}

_log = logging.getLogger("uvicorn.error")

router = APIRouter()


class ConnectApiKeyBody(BaseModel):
    provider: str
    api_key: str = Field(min_length=1, max_length=4096)
    label: str = Field(default="", max_length=100)

    @field_validator("provider", "api_key", "label")
    @classmethod
    def strip_strings(cls, value: str) -> str:
        return value.strip()


# A councilor role is one line of free text, measured in code points.
MAX_ROLE_LENGTH = 300


class CouncilorRef(BaseModel):
    provider: str = Field(min_length=1, max_length=50)
    model: str | None = Field(default=None, max_length=200)
    # The perspective the user assigns this seat; not part of its identity.
    role: str | None = None

    @field_validator("provider")
    @classmethod
    def strip_provider(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Provider ID cannot be blank")
        return value

    @field_validator("model")
    @classmethod
    def strip_model(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return value.strip() or None

    @field_validator("role")
    @classmethod
    def normalize_role(cls, value: str | None) -> str | None:
        if value is None:
            return None
        # One line: every whitespace run, line breaks included, is one space.
        value = " ".join(value.split())
        # The role reaches prompts, CLI arguments, history and the page.
        if any("\ud800" <= char <= "\udfff" for char in value):
            raise ValueError("Role must be valid Unicode text")
        if any(unicodedata.category(char) == "Cc" for char in value):
            raise ValueError("Role cannot contain control characters")
        if len(value) > MAX_ROLE_LENGTH:
            raise ValueError(f"Role must be at most {MAX_ROLE_LENGTH} characters")
        return value or None


class DeliberateBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=100_000)
    councilors: list[CouncilorRef] | None = Field(
        default=None, min_length=1, max_length=12
    )
    synthesize: bool = True
    chair_provider: str | None = Field(default=None, max_length=50)
    chair_model: str | None = Field(default=None, max_length=200)
    # Cross-vendor reasoning depth; None uses each vendor's default (high).
    effort: Literal["low", "medium", "high", "max"] | None = None
    # 1 = independent answers only; 2+ adds debate rounds where councilors see
    # each other's answers and revise.
    rounds: int = Field(default=1, ge=1, le=3)

    @field_validator("chair_provider", "chair_model")
    @classmethod
    def strip_chair(cls, value: str | None) -> str | None:
        return (value.strip() or None) if value is not None else None

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Prompt cannot be blank")
        return value

    @field_validator("councilors")
    @classmethod
    def one_model_per_provider(
        cls, value: list[CouncilorRef] | None
    ) -> list[CouncilorRef] | None:
        if value is None:
            return None
        if len({(ref.provider, ref.model) for ref in value}) != len(value):
            raise ValueError("Councilors must be unique")
        providers = [ref.provider for ref in value]
        if len(set(providers)) != len(providers):
            raise ValueError("Only one model per provider may be active at a time")
        return value


# Keep older labels for custom seats.
MODEL_LABELS = {
    **{model.id: model.label for models in MODELS.values() for model in models},
    "claude-fable-5-1": "Claude Fable 5.1",
    "claude-opus-5": "Claude Opus 5",
    "claude-opus-4-8": "Claude Opus 4.8",
    "claude-fable-5": "Claude Fable 5",
    "claude-sonnet-5": "Claude Sonnet 5",
    "gpt-6.1-sol": "GPT-6.1 Sol",
    "gpt-6-sol": "GPT-6 Sol",
    "gpt-6-astra": "GPT-6 Astra",
    "gpt-5.6-sol": "GPT-5.6 Sol",
    "gpt-5.6-terra": "GPT-5.6 Terra",
    "gpt-5.6-luna": "GPT-5.6 Luna",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "gemini-3.8-flash": "Gemini 3.8 Flash",
    "grok-4.5": "Grok 4.5",
}


def _vault(request: Request):
    return request.app.state.vault


def _auth(request: Request):
    return request.app.state.auth_adapters


def _orchestrator(request: Request) -> CouncilOrchestrator:
    return request.app.state.orchestrator


@router.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return request.app.state.templates.TemplateResponse(
        request,
        "index.html",
        {"app_name": "Council"},
    )


@router.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# Needs no token: the answer proves the server knows the token, which only a
# client that already holds it can check (see app.auth.launch.Challenges).
@router.get(launch.CHALLENGE_PATH)
async def launch_challenge(
    request: Request,
    client: Annotated[str, Query(pattern=launch.CLIENT_NONCE_PATTERN)],
) -> JSONResponse:
    host = launch.served_host(request)
    if host is None:
        raise HTTPException(
            status_code=400,
            detail="This request did not reach the port its address names.",
        )
    challenge = request.app.state.launch_challenges.issue(
        request.app.state.launch_token, client, host
    )
    return JSONResponse(challenge, headers={"Cache-Control": "no-store"})


@router.get("/api/providers")
async def list_providers(request: Request) -> dict[str, Any]:
    settings = get_settings()
    vault = _vault(request)
    auth = _auth(request)
    providers = _orchestrator(request).providers
    vault_error = None
    try:
        connected = {c["provider"]: c for c in vault.list_status()}
    except VaultError as exc:
        connected = {}
        vault_error = str(exc)

    items = []
    for pid, provider in providers.items():
        adapter = auth[pid]
        status = connected.get(pid)
        oauth_ready = False
        if pid == "google":
            oauth_ready = bool(
                settings.google_client_id
                and settings.google_client_secret
                and settings.google_cloud_project
            )
        items.append(
            {
                "id": pid,
                "display_name": adapter.display_name,
                "default_model": provider.default_model,
                "connected": bool(status and status.get("connected")),
                "mode": (status or {}).get("mode"),
                "label": (status or {}).get("label") or "",
                "auth_note": adapter.auth_note,
                "supports_oauth": AuthMode.OAUTH in adapter.supported_modes,
                "oauth_ready": oauth_ready,
                "supports_cli": AuthMode.SESSION in adapter.supported_modes,
                "cli_note": adapter.cli_note,
                "preferred_mode": adapter.preferred_mode.value,
            }
        )

    councilor_pairs = settings.picker_pairs() or [
        (pid, provider.default_model) for pid, provider in providers.items()
    ]
    defaults = set(settings.councilor_pairs())
    councilors = [
        {
            "provider": pid,
            "model": model,
            "label": MODEL_LABELS.get(model, model),
            "default_seat": not defaults or (pid, model) in defaults,
            "connected": pid in connected and bool(connected[pid].get("connected")),
        }
        for pid, model in councilor_pairs
        if pid in providers
    ]
    return {
        "providers": items,
        "councilors": councilors,
        "chair_provider": settings.chair_provider,
        "chair_model": settings.chair_model,
        "vault_error": vault_error,
    }


class ResetConnectionsBody(BaseModel):
    confirm: Literal[True]


@router.post("/api/connections/reset")
async def reset_connections(
    request: Request, body: ResetConnectionsBody
) -> dict[str, Any]:
    backups = _vault(request).reset()
    for adapter in _auth(request).values():
        adapter.invalidate_oauth()
    return {"ok": True, "backups": [str(path) for path in backups]}


@router.post("/api/connections/api-key")
async def connect_api_key(request: Request, body: ConnectApiKeyBody) -> dict[str, Any]:
    auth = _auth(request)
    if body.provider not in auth:
        raise HTTPException(status_code=404, detail="Unknown provider")
    adapter = auth[body.provider]
    try:
        cred = adapter.from_api_key(body.api_key, label=body.label)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _vault(request).save(cred)
    adapter.invalidate_oauth()
    return {
        "ok": True,
        "provider": body.provider,
        "mode": cred.mode.value,
        "label": cred.label,
    }


class ConnectCliBody(BaseModel):
    provider: str = Field(min_length=1, max_length=50)

    @field_validator("provider")
    @classmethod
    def strip_provider(cls, value: str) -> str:
        return value.strip()


def _check_cli(provider: str, configured: str) -> str:
    """Probe the installed binary without signing in or running inference."""
    binary = resolve_cli(configured)
    if provider == "openai":
        validated_codex_features(binary)
    elif provider == "google":
        validate_antigravity(binary)
    elif provider == "anthropic" and not cli_supports(
        binary, "--disable-slash-commands"
    ):
        raise RuntimeError(
            "This Claude CLI lacks --disable-slash-commands. Update Claude Code or connect an API key."
        )
    return binary


@router.post("/api/connections/cli")
async def connect_cli(request: Request, body: ConnectCliBody) -> dict[str, Any]:
    auth = _auth(request)
    if body.provider not in auth:
        raise HTTPException(status_code=404, detail="Unknown provider")
    setting = CLI_SETTING_BY_PROVIDER.get(body.provider)
    if not setting:
        raise HTTPException(
            status_code=422,
            detail=f"{auth[body.provider].display_name} has no subscription CLI mode",
        )
    cli_cmd = getattr(get_settings(), setting)
    vault = _vault(request)
    version = vault.connection_version(body.provider)
    try:
        cli_path = await asyncio.to_thread(_check_cli, body.provider, cli_cmd)
    except (RuntimeError, OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    cred = ProviderCredential(
        provider=body.provider,
        mode=AuthMode.SESSION,
        secret=cli_path,
        label="Subscription (CLI)",
        metadata={"cli": cli_cmd},
    )
    if not vault.save(cred, expected_version=version):
        raise HTTPException(
            status_code=409,
            detail="The connection changed while checking the CLI. Please try again.",
        )
    auth[body.provider].invalidate_oauth()
    return {"ok": True, "provider": body.provider, "mode": cred.mode.value}


@router.delete("/api/connections/{provider}")
async def disconnect(request: Request, provider: str) -> dict[str, Any]:
    ok = _vault(request).delete(provider)
    if provider in _auth(request):
        _auth(request)[provider].invalidate_oauth()
    if not ok:
        raise HTTPException(status_code=404, detail="Provider not connected")
    return {"ok": True, "provider": provider}


# POST, so the page can send its launch token; it then opens the returned URL.
@router.post("/auth/google/start")
async def google_oauth_start(request: Request) -> dict[str, str]:
    adapter = _auth(request)["google"]
    started = adapter.start_oauth()
    if not started:
        raise HTTPException(
            status_code=400,
            detail=(
                "Google OAuth is not configured. Set GOOGLE_CLIENT_ID, "
                "GOOGLE_CLIENT_SECRET, and GOOGLE_CLOUD_PROJECT in .env"
            ),
        )
    return {"authorization_url": started["authorization_url"]}


def _sign_in_failed(code: str) -> RedirectResponse:
    # Google sends the browser here, so a bare error would replace the page.
    # The page has its own text for each code (GOOGLE_ERRORS in ui-utils.js).
    return RedirectResponse(f"/?google_error={code}")


@router.get("/auth/google/callback")
async def google_oauth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
) -> RedirectResponse:
    if error:
        return _sign_in_failed("cancelled" if error == "access_denied" else "failed")
    if not code or not state:
        return _sign_in_failed("failed")
    adapter = _auth(request)["google"]
    try:
        cred = await adapter.finish_oauth(code, state)
    except OAuthError as exc:
        _log.warning("Google sign-in failed: %s", exc)
        return _sign_in_failed(exc.code)
    except Exception:  # noqa: BLE001 -- the browser must land on the page
        _log.exception("Google sign-in failed")
        return _sign_in_failed("failed")
    try:
        _vault(request).save(cred)
    except (VaultError, OSError) as exc:
        _log.error("The Google connection could not be saved: %s", exc)
        return _sign_in_failed("unsaved")
    adapter.invalidate_oauth()
    return RedirectResponse("/?connected=google")


class PreflightBody(BaseModel):
    provider: str = Field(min_length=1, max_length=50)
    model: str | None = Field(default=None, max_length=200)


@router.post("/api/preflight")
async def preflight(request: Request, body: PreflightBody) -> dict[str, Any]:
    orch = _orchestrator(request)
    if body.provider not in orch.providers:
        raise HTTPException(status_code=404, detail="Unknown provider")
    if not _vault(request).get(body.provider):
        return {"ok": False, "provider": body.provider, "error": "Not connected"}
    # A minimal, cheap real call — the only way to know a model is actually
    # served for this auth mode (subscription CLIs differ from the API).
    reply = await orch._run_seat(
        body.provider,
        body.model,
        [CouncilMessage(role="user", content="Reply with the single word: OK")],
        "low",
        0,
    )
    return {
        "ok": reply.ok,
        "provider": body.provider,
        "model": safe_json(reply.model),
        "latency_ms": reply.latency_ms,
        "error": safe_json(reply.error),
    }


@router.get("/api/history")
async def history_list(
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    offset: Annotated[int, Query(ge=0, le=10_000)] = 0,
) -> dict[str, Any]:
    return await db.history_page(limit, offset)


@router.get("/api/history/{deliberation_id}")
async def history_get(
    deliberation_id: Annotated[int, Path(ge=1, le=2**63 - 1)],
) -> dict[str, Any]:
    data = await db.get_deliberation(deliberation_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Deliberation not found")
    return data


@router.delete("/api/history/{deliberation_id}")
async def history_delete(
    deliberation_id: Annotated[int, Path(ge=1, le=2**63 - 1)],
) -> dict[str, Any]:
    if not await db.delete_deliberation(deliberation_id):
        raise HTTPException(status_code=404, detail="Deliberation not found")
    return {"ok": True, "id": deliberation_id}


def _validate_deliberation(request: Request, body: DeliberateBody) -> None:
    known_providers = set(_orchestrator(request).providers)
    if body.councilors is not None:
        unknown = sorted({ref.provider for ref in body.councilors} - known_providers)
        if unknown:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown provider(s): {', '.join(unknown)}",
            )
    if body.chair_provider is not None and body.chair_provider not in known_providers:
        raise HTTPException(status_code=422, detail="Unknown chair provider")


async def _deliberate(
    request: Request, body: DeliberateBody, on_event=None
) -> dict[str, Any]:
    result = await _orchestrator(request).deliberate(
        body.prompt,
        councilors=(
            None
            if body.councilors is None
            else [(ref.provider, ref.model) for ref in body.councilors]
        ),
        synthesize=body.synthesize,
        chair_provider=body.chair_provider,
        chair_model=body.chair_model,
        effort=body.effort,
        rounds=body.rounds,
        on_event=on_event,
        roles={
            (ref.provider, ref.model): ref.role
            for ref in body.councilors or ()
            if ref.role
        },
    )
    # Normalize once so an invalid provider string cannot make the result or
    # its saved history unreadable, regardless of the response transport.
    payload = safe_json(result.to_dict())
    # A deliberation can cost minutes of reasoning; never throw the result away
    # over a persistence hiccup — return it even if the history write fails.
    try:
        saved = await db.save_deliberation(
            payload, effort=body.effort, rounds=len(result.rounds)
        )
        payload["id"] = saved["id"]
        payload["created_at"] = saved["created_at"]
    except Exception as exc:  # noqa: BLE001 — degrade gracefully, don't 500
        payload["persist_error"] = safe_json(str(exc))
    return payload


@router.post("/api/deliberate")
async def deliberate(request: Request, body: DeliberateBody) -> dict[str, Any]:
    _validate_deliberation(request, body)
    return await _deliberate(request, body)


class DeliberationStream(StreamingResponse):
    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self.body_iterator.aclose()


@router.post("/api/deliberate/stream")
async def deliberate_stream(
    request: Request, body: DeliberateBody
) -> StreamingResponse:
    _validate_deliberation(request, body)

    async def events():
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        async def run():
            try:
                data = await _deliberate(request, body, queue.put_nowait)
                queue.put_nowait({"type": "result", "data": data})
            except Exception as exc:  # noqa: BLE001 -- stream error boundary
                queue.put_nowait(
                    {"type": "error", "error": str(exc) or "Deliberation failed"}
                )

        task = asyncio.create_task(run())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=1)
                except TimeoutError:
                    event = {"type": "heartbeat"}
                if event.get("error"):
                    event["error"] = safe_json(event["error"])
                yield json.dumps(event, ensure_ascii=True, allow_nan=False) + "\n"
                if event["type"] in {"result", "error"}:
                    break
        finally:
            # On a client disconnect Starlette cancels this generator through an
            # anyio scope that re-delivers cancellation on every loop iteration.
            # Awaiting the task directly would forward each of those into it and
            # abort the providers' awaited cleanup, so cancel it once and wait
            # for it shielded. run() is the error boundary; nothing to re-raise.
            task.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.wait({task})
            if not task.cancelled():
                task.exception()

    return DeliberationStream(
        events(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-store"},
    )
