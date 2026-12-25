from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterable, Iterable
from typing import Any

from anthropic import AsyncAnthropic

from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.model_catalog import PROVIDER_DEFAULTS
from app.providers import (
    BilledAttempt,
    CouncilMessage,
    InferenceUsage,
    LLMProvider,
    ProviderReply,
    redact,
)
from app.providers.cli_runner import (
    cli_json_result,
    cli_supports,
    render_cli_messages,
    resolve_cli,
    run_cli,
)
from app.providers.retry import with_backoff

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_EFFORT = "high"
BASE_URL = "https://api.anthropic.com"

# Whether a model that declines before writing anything still charges for the
# input depends on the refusal category; a refusal partway through always does.
_BILLED_REFUSALS = frozenset({"bio", "frontier_llm", "reasoning_extraction"})
_UNBILLED_REFUSALS = frozenset({None, "cyber", "cryptanalysis", "general_harms"})

_TRUNCATED = {
    "max_tokens": "the output-token limit",
    "model_context_window_exceeded": "the model's context window",
}


def _needs_refusal_fallback(model: str) -> bool:
    # Sonnet 5.5 and 5.6 accept the "default" form this app sends. Sonnet 5 and
    # Haiku 5.5 have no server-side fallback.
    return model.startswith(
        (
            "claude-fable",
            "claude-mythos",
            "claude-opus-5",
            "claude-sonnet-5-5",
            "claude-sonnet-5-6",
        )
    )


def _thinking_options(model: str, effort: str) -> dict:
    if model.startswith(
        (
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
            "claude-opus-5",
            "claude-sonnet-5",
            "claude-haiku-5-5",
            "claude-fable",
            "claude-mythos",
        )
    ):
        return {
            "max_tokens": 64000,
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": effort},
        }
    if model.startswith(("claude-haiku-4-5", "claude-sonnet-4", "claude-opus-4")):
        return {
            "max_tokens": 16000,
            "thinking": {
                "type": "enabled",
                "budget_tokens": {
                    "low": 1024,
                    "medium": 4096,
                    "high": 8192,
                    "max": 12000,
                }[effort],
            },
        }
    return {"max_tokens": 16000}


def _message_snapshot(stream: object) -> object | None:
    # The SDK property asserts that a snapshot exists, and none does until
    # message_start arrives (under `python -O` it is None instead).
    try:
        return stream.current_message_snapshot
    except (AssertionError, AttributeError, RuntimeError):
        return None


async def _completed_message(stream: AsyncIterable[Any]) -> object:
    # get_final_message() also returns the current snapshot on early EOF.
    # Both SDK stream variants provide the assembled message on message_stop.
    async for event in stream:
        if event.type == "message_stop":
            if getattr(event.message, "stop_reason", None):
                return event.message
            break
    raise RuntimeError("Anthropic stream ended before a complete message.")


def _client(credential: ProviderCredential, timeout: float) -> AsyncAnthropic:
    """An SDK client that ignores exported ANTHROPIC_* settings.

    ANTHROPIC_BASE_URL and ANTHROPIC_CUSTOM_HEADERS are often exported for other
    tools. The SDK would send this connection's key and prompts there.
    """
    client = AsyncAnthropic(
        api_key=credential.secret,
        base_url=BASE_URL,
        timeout=timeout,
        max_retries=0,
    )
    client._custom_headers = {}
    return client


def _input_tokens(usage: object) -> int:
    # Cached input is reported apart from input_tokens. This app requests no
    # caching, but a fallback attempt can show the credit for it there.
    return sum(
        int(getattr(usage, name, 0) or 0)
        for name in (
            "input_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
    )


def _served_model(message: object) -> str | None:
    """The model whose text ends the message.

    `model` names the one that opened the stream. After a refusal partway
    through, only the last fallback block names the model that took over.
    """
    for block in reversed(getattr(message, "content", None) or ()):
        if getattr(block, "type", None) == "fallback":
            model = getattr(getattr(block, "to", None), "model", None)
            if model:
                return model
    return getattr(message, "model", None)


def _billed_attempts(message: object) -> tuple[list[BilledAttempt], bool]:
    """The model attempts Anthropic charges for, and whether that is uncertain.

    The top-level usage describes only the attempt that produced the message.
    `usage.iterations` also lists each model that declined before it, whether
    or not that attempt is billed.
    """
    usage = getattr(message, "usage", None)
    refused = getattr(message, "stop_reason", None) == "refusal"
    entries = list(getattr(usage, "iterations", None) or ())
    models = [getattr(entry, "model", None) for entry in entries]
    if not entries:
        entries, models = [usage], [_served_model(message)]
    # One fallback block per model that handed over, in the order they ran.
    categories: list[object] = [
        getattr(getattr(block, "trigger", None), "category", "unknown")
        for block in getattr(message, "content", None) or ()
        if getattr(block, "type", None) == "fallback"
    ]
    if refused:
        stop_details = getattr(message, "stop_details", None)
        categories.append(getattr(stop_details, "category", None))
    declined = len(entries) if refused else len(entries) - 1
    if len(categories) != declined:
        categories = ["unknown"] * declined

    billed: list[BilledAttempt] = []
    uncertain = False
    for index, (entry, model) in enumerate(zip(entries, models, strict=True)):
        output = int(getattr(entry, "output_tokens", 0) or 0)
        if index < declined and not output:
            category = categories[index]
            if category not in _BILLED_REFUSALS:
                uncertain |= category not in _UNBILLED_REFUSALS
                continue
        if not model:
            uncertain = True
            continue
        billed.append(BilledAttempt(str(model), _input_tokens(entry), output))
    return billed, uncertain


def _answer_text(blocks: Iterable[object]) -> str:
    """Join text blocks. A fallback model continues mid-sentence from the text
    the first model wrote, so nothing goes between those two."""
    text = ""
    continues = True
    for block in blocks:
        if getattr(block, "type", None) == "fallback":
            continues = True
        elif piece := getattr(block, "text", None):
            text += piece if continues else f"\n{piece}"
            continues = False
    return text.strip()


class AnthropicProvider(LLMProvider):
    id = "anthropic"
    display_name = "Anthropic"
    default_model = PROVIDER_DEFAULTS[id]

    def __init__(self) -> None:
        self.default_model = get_settings().anthropic_model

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
        usage_state = InferenceUsage()
        try:
            settings = get_settings()
            level = effort or DEFAULT_EFFORT
            if credential.mode == AuthMode.SESSION:
                binary = resolve_cli(settings.claude_cli)
                argv = [
                    binary,
                    "-p",
                    "--output-format",
                    "json",
                    "--model",
                    model_name,
                    "--tools",
                    "",
                    "--setting-sources",
                    "user",
                    "--strict-mcp-config",
                    "--disable-slash-commands",
                    "--no-session-persistence",
                    "--settings",
                    '{"disableAllHooks":true}',
                ]
                # Replaces Claude Code's default coding-agent prompt, so council
                # and untrusted-reply instructions keep system authority. Only
                # the app's fixed instructions go in argv; user and model text
                # stay on stdin.
                system = "\n\n".join(m.content for m in messages if m.role == "system")
                if system:
                    argv += ["--system-prompt", system]
                if await asyncio.to_thread(cli_supports, binary, "--safe-mode"):
                    argv.append("--safe-mode")
                native_effort = await asyncio.to_thread(
                    cli_supports, binary, "--effort"
                )
                if native_effort:
                    argv += ["--effort", level]
                out = await run_cli(
                    argv,
                    stdin_text=render_cli_messages(
                        [m for m in messages if m.role != "system"],
                        None if native_effort else level,
                    ),
                    timeout=settings.request_timeout_seconds,
                    extra_env={
                        "ENABLE_CLAUDEAI_MCP_SERVERS": "false",
                        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                        # Without this, `@path` in the question or in another
                        # councilor's answer attaches that local file.
                        "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
                    },
                )
                data = cli_json_result(out)
                if data is None:
                    raise RuntimeError("Claude CLI returned no readable result.")
                if data.get("is_error"):
                    raise RuntimeError(str(data.get("result"))[:600])
                content = (data.get("result") or "").strip()
                if not content:
                    raise RuntimeError("Claude CLI returned no text response.")
                raw = {"cli": "claude"}
                if not native_effort:
                    raw["warnings"] = [
                        "This Claude CLI has no native effort flag; effort was supplied as prompt guidance."
                    ]
                return ProviderReply(
                    provider=self.id,
                    model=data.get("model") or model_name,
                    content=content,
                    latency_ms=int((time.perf_counter() - started) * 1000),
                    billing="subscription",
                    raw=raw,
                )
            kwargs = {
                "model": model_name,
                "messages": [
                    {"role": m.role, "content": m.content}
                    for m in messages
                    if m.role in {"user", "assistant"}
                ]
                or [{"role": "user", "content": ""}],
                **_thinking_options(model_name, level),
            }
            system = "\n\n".join(m.content for m in messages if m.role == "system")
            if system:
                kwargs["system"] = system
            async with _client(credential, settings.request_timeout_seconds) as client:
                endpoint = (
                    client.beta.messages
                    if _needs_refusal_fallback(model_name)
                    else client.messages
                )
                if _needs_refusal_fallback(model_name):
                    kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")

                async def _call() -> object:
                    nonlocal model_name
                    try:
                        async with endpoint.stream(**kwargs) as stream:
                            usage_state.response_received = True
                            try:
                                final = await _completed_message(stream)
                                usage_state.has_final_usage = (
                                    getattr(final, "usage", None) is not None
                                )
                                return final
                            finally:
                                # Keep observed billing on cancellation/stream failure.
                                # Best effort: nothing is observed before
                                # message_start, and this must never replace the
                                # error or cancellation already propagating.
                                try:
                                    snapshot = _message_snapshot(stream)
                                    usage = getattr(snapshot, "usage", None)
                                    if usage is not None:
                                        model_name = (
                                            _served_model(snapshot) or model_name
                                        )
                                        if usage_state.has_final_usage:
                                            attempts, uncertain = _billed_attempts(
                                                snapshot
                                            )
                                            usage_state.record_attempts(
                                                attempts,
                                                model_name,
                                                uncertain=uncertain,
                                            )
                                        else:
                                            usage_state.record(
                                                _input_tokens(usage),
                                                int(
                                                    getattr(usage, "output_tokens", 0)
                                                    or 0
                                                ),
                                                model_name,
                                                final=False,
                                            )
                                except Exception:  # noqa: BLE001
                                    usage_state.uncertain = True
                    except Exception as exc:
                        if usage_state.input_tokens or usage_state.output_tokens:
                            raise RuntimeError(
                                f"Anthropic stream interrupted after usage was reported: {str(exc) or type(exc).__name__}"
                            ) from exc
                        raise

                usage_state.started = True
                resp = await with_backoff(
                    _call, timeout_seconds=settings.request_timeout_seconds
                )
            stop = getattr(resp, "stop_reason", None)
            model_name = _served_model(resp) or model_name
            if stop == "refusal":
                category = getattr(
                    getattr(resp, "stop_details", None), "category", None
                )
                raise RuntimeError(
                    "Anthropic declined the request"
                    + (f" (category: {category})." if category else ".")
                )
            content = _answer_text(resp.content)
            limit = _TRUNCATED.get(stop)
            if not content:
                raise RuntimeError(
                    f"Anthropic hit {limit} before any text."
                    if limit
                    else "Anthropic returned no text response."
                )
            if limit:
                content += f"\n\n_[truncated: hit {limit}]_"
            return ProviderReply(
                provider=self.id,
                model=model_name,
                content=content,
                latency_ms=int((time.perf_counter() - started) * 1000),
                truncated=limit is not None,
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                raw={
                    "id": getattr(resp, "id", None),
                    "stop_reason": stop,
                    "served_model": model_name,
                    **usage_state.cost_details(),
                },
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderReply(
                provider=self.id,
                model=model_name,
                content="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=redact(str(exc), credential) or "Anthropic request timed out.",
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                billing="subscription"
                if credential.mode == AuthMode.SESSION
                else "api",
                raw=usage_state.error_details(exc),
            )
