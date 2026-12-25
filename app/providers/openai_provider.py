from __future__ import annotations

import asyncio
import re
import time

from openai import AsyncOpenAI

from app.auth import AuthMode, ProviderCredential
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
    codex_features,
    codex_login_home,
    private_workspace,
    render_cli_messages,
    resolve_cli,
    run_cli,
)
from app.providers.retry import with_backoff

BASE_URL = "https://api.openai.com/v1"

# Without this switch Codex can run commands, so its absence fails closed.
_CODEX_REQUIRED_DISABLES = ("shell_tool",)
# Disabled when the installed Codex lists them (`codex features list`); older
# builds don't always have a separate switch for each capability.
_CODEX_OPTIONAL_DISABLES = (
    "unified_exec",
    "unified_exec_tty",
    "shell_snapshot",
    "code_mode",
    "code_mode_host",
    "multi_agent",
    "multi_agent_v2",
    "goals",
    "apps",
    "plugins",
    "remote_plugin",
    "tool_suggest",
    "skill_mcp_dependency_install",
    "hooks",
    "browser_use",
    "browser_use_external",
    "in_app_browser",
    "in_app_local_automation",
    "computer_use",
    "image_generation",
    "view_image",
    "model_catalog_lookup",
    "sleep_tool",
    "memories",
    "standalone_web_search",
    "default_mode_request_user_input",
    "request_permissions_tool",
)
# --strict-config rejects unknown keys, so these fail closed if Codex drops one.
_CODEX_CONFIG = (
    'web_search="disabled"',
    "tools.experimental_request_user_input.enabled=false",
    # No project AGENTS.md, and no project root above the private workspace.
    # codex_login_home keeps out the personal one.
    "project_doc_max_bytes=0",
    "project_root_markers=[]",
)


def validated_codex_features(binary: str) -> frozenset[str]:
    """Check the resolved binary when connecting and again before each call."""
    features = codex_features(binary)
    if not features.issuperset(_CODEX_REQUIRED_DISABLES):
        raise RuntimeError(
            "This Codex CLI cannot disable its shell tool; update codex before using subscription mode, or connect an OpenAI API key."
        )
    return features


def _toml_string(value: str) -> str:
    """TOML basic string for a `-c key=value` override.

    Codex uses a value that fails to parse as TOML literally, so quotes,
    backslashes and control characters are escaped to round-trip exactly.
    """
    return (
        '"'
        + "".join(
            f"\\u{ord(ch):04x}" if ch in '"\\' or ord(ch) < 0x20 or ch == "\x7f" else ch
            for ch in value
        )
        + '"'
    )


def _usage_tokens(resp: object) -> tuple[int, int]:
    usage = getattr(resp, "usage", None)
    inp = getattr(usage, "input_tokens", None)
    out = getattr(usage, "output_tokens", None)
    return int(
        inp if inp is not None else getattr(usage, "prompt_tokens", 0) or 0
    ), int(out if out is not None else getattr(usage, "completion_tokens", 0) or 0)


def api_client(
    credential: ProviderCredential, *, base_url: str, timeout: float
) -> AsyncOpenAI:
    """An SDK client that ignores exported OPENAI_* settings.

    OPENAI_BASE_URL, OPENAI_ORG_ID, OPENAI_PROJECT_ID and OPENAI_CUSTOM_HEADERS
    are often exported for other tools. The SDK would send this connection's
    key and prompts to that address, and those headers to xAI as well.
    """
    client = AsyncOpenAI(
        api_key=credential.secret,
        base_url=base_url,
        timeout=timeout,
        # with_backoff owns retries; SDK-level retries would compound.
        max_retries=0,
    )
    client.organization = client.project = None
    client._custom_headers = {}
    return client


def _cache_options(model: str) -> dict:
    """Turn off prompt caching where writing to the cache costs extra.

    From GPT-5.6 on, OpenAI caches long prompts by default and bills the write
    at 1.25x the input rate, which most council prompts, sent once, never earn
    back. Older models write for free, and the option is not documented for them.
    """
    match = re.match(r"gpt-(\d+)(?:\.(\d+))?(?![\d.])", model)
    if not match or (int(match[1]), int(match[2] or 0)) < (5, 6):
        return {}
    # With no explicit breakpoint in the request, nothing is cached.
    return {"prompt_cache_options": {"mode": "explicit"}}


def _api_effort(model: str, effort: str) -> str:
    # The GPT-6 family, including its point releases, accepts max.
    if effort == "max" and not model.startswith(("gpt-6", "gpt-5.6")):
        return "xhigh"
    return effort


class _ResponseFailed(RuntimeError):
    """A Responses API request that stopped without a usable answer."""

    def __init__(self, provider: str, status: str | None, error: object) -> None:
        self.code = getattr(error, "code", None)
        message = getattr(error, "message", None)
        detail = " — ".join(str(item) for item in (self.code, message) if item)
        super().__init__(
            f"{provider} response {status or 'failed'}"
            + (f": {detail[:600]}" if detail else ".")
        )


def _response_text(resp: object, provider: str) -> tuple[str, bool, dict]:
    # Responses may have partial text even on failure. Some compatible APIs
    # omit status entirely. An explicit 'incomplete' answer remains visible
    # with its existing warning.
    status = getattr(resp, "status", None)
    error = getattr(resp, "error", None)
    if error is not None or status not in (None, "completed", "incomplete"):
        raise _ResponseFailed(provider, status, error)
    content = (getattr(resp, "output_text", None) or "").strip()
    refusals = [
        getattr(part, "refusal", "")
        for item in (getattr(resp, "output", None) or [])
        for part in (getattr(item, "content", None) or [])
        if getattr(part, "type", None) == "refusal"
    ]
    if refusals:
        content = "\n\n".join([content, *refusals]).strip()
    reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
    truncated = status == "incomplete"
    raw = {"id": getattr(resp, "id", None), "finish_reason": reason or status}
    if truncated and content:
        content += f"\n\n_[incomplete: {reason or 'provider ended generation early'}]_"
    if not content:
        raise RuntimeError(
            f"{provider} returned no text response"
            + (f" ({reason or status})" if reason or status else "")
            + "."
        )
    return content, truncated, raw


class OpenAIProvider(LLMProvider):
    id = "openai"
    display_name = "OpenAI"
    default_model = PROVIDER_DEFAULTS[id]

    def __init__(self) -> None:
        self.default_model = get_settings().openai_model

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
            settings = get_settings()
            level = _api_effort(model_name, effort or settings.openai_reasoning_effort)
            if credential.mode == AuthMode.SESSION:
                binary = resolve_cli(settings.codex_cli)
                features = await asyncio.to_thread(validated_codex_features, binary)
                disabled = [
                    *_CODEX_REQUIRED_DISABLES,
                    *(name for name in _CODEX_OPTIONAL_DISABLES if name in features),
                ]
                with private_workspace() as cwd:
                    out_file = cwd / "response.txt"
                    argv = [
                        binary,
                        "exec",
                        "--output-last-message",
                        str(out_file),
                        "-s",
                        "read-only",
                        "--skip-git-repo-check",
                        "-m",
                        model_name,
                        *(arg for name in disabled for arg in ("--disable", name)),
                        *(arg for option in _CODEX_CONFIG for arg in ("-c", option)),
                        "--ignore-user-config",
                        "--ignore-rules",
                        "--strict-config",
                        "--ephemeral",
                        "-c",
                        f'model_reasoning_effort="{level}"',
                    ]
                    # Council instructions go in a developer message, above the
                    # user turn that carries the transcript; Codex rejects blank
                    # developer_instructions. Only the app's fixed instructions
                    # go in argv; user and model text stay on stdin.
                    system = "\n\n".join(
                        m.content for m in messages if m.role == "system"
                    )
                    if system.strip():
                        argv += ["-c", f"developer_instructions={_toml_string(system)}"]
                    with codex_login_home(cwd) as login_env:
                        await run_cli(
                            argv,
                            stdin_text=render_cli_messages(
                                [m for m in messages if m.role != "system"]
                            ),
                            timeout=settings.request_timeout_seconds,
                            cwd=cwd,
                            extra_env=login_env,
                        )
                    content = (
                        out_file.read_text("utf-8", "replace").strip()
                        if out_file.exists()
                        else ""
                    )
                if not content:
                    raise RuntimeError(
                        "Codex CLI produced no message — run `codex login` to refresh your ChatGPT session, then retry."
                    )
                return ProviderReply(
                    provider=self.id,
                    model=model_name,
                    content=content,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    billing="subscription",
                    raw={"cli": "codex"},
                )
            if credential.mode != AuthMode.API_KEY:
                raise ValueError("OpenAI requires an API key or Codex CLI login.")
            async with api_client(
                credential,
                base_url=BASE_URL,
                timeout=settings.request_timeout_seconds,
            ) as client:
                usage_state.started = True
                resp = await with_backoff(
                    lambda: client.responses.create(
                        model=model_name,
                        reasoning={"effort": level},
                        instructions="\n\n".join(
                            m.content for m in messages if m.role == "system"
                        )
                        or None,
                        input=[
                            {"role": m.role, "content": m.content}
                            for m in messages
                            if m.role != "system"
                        ],
                        store=False,
                        **_cache_options(model_name),
                    ),
                    timeout_seconds=settings.request_timeout_seconds,
                )
                usage_state.response_received = True
                in_tok, out_tok = _usage_tokens(resp)
                usage_state.record(
                    in_tok,
                    out_tok,
                    getattr(resp, "model", None) or model_name,
                    final=getattr(resp, "usage", None) is not None,
                )
            content, truncated, raw = _response_text(resp, "OpenAI")
            return ProviderReply(
                provider=self.id,
                model=usage_state.model or model_name,
                content=content,
                latency_ms=int((time.perf_counter() - started) * 1000),
                input_tokens=in_tok,
                output_tokens=out_tok,
                truncated=truncated,
                raw=raw,
            )
        except Exception as exc:  # noqa: BLE001 — surface to council UI
            return ProviderReply(
                provider=self.id,
                model=usage_state.model or model_name,
                content="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=redact(str(exc), credential) or "OpenAI request timed out.",
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                billing="subscription"
                if credential.mode == AuthMode.SESSION
                else "api",
                raw=usage_state.error_details(exc),
            )
