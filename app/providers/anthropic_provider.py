from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterable
from typing import Any

from anthropic import AsyncAnthropic

from app.auth import AuthMode, ProviderCredential
from app.config import get_settings
from app.model_catalog import PROVIDER_DEFAULTS
from app.providers import (
    CouncilMessage,
    InferenceUsage,
    LLMProvider,
    ProviderReply,
)
from app.providers.cli_runner import (
    cli_supports,
    render_cli_messages,
    resolve_cli,
    run_cli,
)
from app.providers.retry import with_backoff

FALLBACK_BETA = "server-side-fallback-2026-07-01"
DEFAULT_EFFORT = "high"


def _needs_refusal_fallback(model: str) -> bool:
    # Sonnet 5.5 accepts the "default" form this app sends. Sonnet 5 and
    # Haiku 5.5 have no server-side fallback.
    return model.startswith(
        ("claude-fable", "claude-mythos", "claude-opus-5", "claude-sonnet-5-5")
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
        in_tok = out_tok = 0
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
                    },
                )
                data = json.loads(out)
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
            async with AsyncAnthropic(
                api_key=credential.secret,
                timeout=settings.request_timeout_seconds,
                max_retries=0,
            ) as client:
                endpoint = (
                    client.beta.messages
                    if _needs_refusal_fallback(model_name)
                    else client.messages
                )
                if _needs_refusal_fallback(model_name):
                    kwargs.update(betas=[FALLBACK_BETA], fallbacks="default")

                async def _call() -> object:
                    nonlocal in_tok, out_tok, model_name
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
                                            getattr(snapshot, "model", None)
                                            or model_name
                                        )
                                        in_tok = int(
                                            getattr(usage, "input_tokens", 0) or 0
                                        )
                                        out_tok = int(
                                            getattr(usage, "output_tokens", 0) or 0
                                        )
                                        usage_state.record(
                                            in_tok,
                                            out_tok,
                                            model_name,
                                            final=usage_state.has_final_usage,
                                        )
                                except Exception:  # noqa: BLE001
                                    pass
                    except Exception as exc:
                        if in_tok or out_tok:
                            raise RuntimeError(
                                f"Anthropic stream interrupted after usage was reported: {str(exc) or type(exc).__name__}"
                            ) from exc
                        raise

                usage_state.started = True
                resp = await with_backoff(
                    _call, timeout_seconds=settings.request_timeout_seconds
                )
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            stop = getattr(resp, "stop_reason", None)
            model_name = getattr(resp, "model", None) or model_name
            if stop == "refusal":
                category = getattr(
                    getattr(resp, "stop_details", None), "category", None
                )
                raise RuntimeError(
                    "Anthropic declined the request"
                    + (f" (category: {category})." if category else ".")
                )
            content = "\n".join(
                block.text for block in resp.content if getattr(block, "text", None)
            ).strip()
            if not content:
                raise RuntimeError(
                    "Anthropic hit the output-token limit before any text."
                    if stop == "max_tokens"
                    else "Anthropic returned no text response."
                )
            truncated = stop == "max_tokens"
            if truncated:
                content += "\n\n_[truncated: hit the output-token limit]_"
            return ProviderReply(
                provider=self.id,
                model=model_name,
                content=content,
                latency_ms=int((time.perf_counter() - started) * 1000),
                truncated=truncated,
                input_tokens=in_tok,
                output_tokens=out_tok,
                raw={
                    "id": getattr(resp, "id", None),
                    "stop_reason": stop,
                    "served_model": model_name,
                },
            )
        except Exception as exc:  # noqa: BLE001
            return ProviderReply(
                provider=self.id,
                model=model_name,
                content="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=str(exc) or "Anthropic request timed out.",
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                billing="subscription"
                if credential.mode == AuthMode.SESSION
                else "api",
                raw=usage_state.error_details(exc),
            )
