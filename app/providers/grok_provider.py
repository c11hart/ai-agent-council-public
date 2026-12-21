from __future__ import annotations

import re
import time

from openai import AsyncOpenAI

from app.auth import ProviderCredential
from app.config import get_settings
from app.model_catalog import PROVIDER_DEFAULTS
from app.providers import (
    CouncilMessage,
    InferenceUsage,
    LLMProvider,
    ProviderReply,
)
from app.providers.openai_provider import _response_text, _usage_tokens
from app.providers.retry import with_backoff

# Grok reasoning effort: low | medium | high, plus "xhigh" from grok-4.6 on.
# There is no "max" (or "none" — reasoning can't be disabled), so "max" maps to
# the model's own ceiling.
_XHIGH_SINCE = (4, 6)


def _effort_for(model: str, effort: str) -> str:
    if effort != "max":
        return effort
    m = re.match(r"grok-(\d+)(?:\.(\d+))?", model)
    version = (int(m[1]), int(m[2] or 0)) if m else (0, 0)
    return "xhigh" if version >= _XHIGH_SINCE else "high"


class GrokProvider(LLMProvider):
    """xAI Grok — OpenAI-compatible API."""

    id = "grok"
    display_name = "Grok"
    default_model = PROVIDER_DEFAULTS[id]

    def __init__(self) -> None:
        self.default_model = get_settings().grok_model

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
            # Grok 4.x always reasons (effort defaults to "high").
            kwargs: dict = {}
            if effort:
                kwargs["reasoning"] = {"effort": _effort_for(model_name, effort)}
            async with AsyncOpenAI(
                api_key=credential.secret,
                base_url="https://api.x.ai/v1",
                timeout=settings.request_timeout_seconds,
                # with_backoff owns retries; SDK-level retries would compound.
                max_retries=0,
            ) as client:
                usage_state.started = True
                resp = await with_backoff(
                    lambda: client.responses.create(
                        model=model_name,
                        store=False,
                        input=[
                            {"role": message.role, "content": message.content}
                            for message in messages
                        ],
                        **kwargs,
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
            content, truncated, raw = _response_text(resp, "xAI")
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
        except Exception as exc:  # noqa: BLE001
            return ProviderReply(
                provider=self.id,
                model=usage_state.model or model_name,
                content="",
                latency_ms=int((time.perf_counter() - started) * 1000),
                error=str(exc) or "xAI request timed out.",
                input_tokens=usage_state.input_tokens,
                output_tokens=usage_state.output_tokens,
                raw=usage_state.error_details(exc),
            )
