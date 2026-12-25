from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from app.auth import AuthMode, ProviderCredential

_MODEL_ERRORS = frozenset(
    {
        "invalid_model",
        "model_access_denied",
        "model_not_available",
        "model_not_found",
        "model_not_supported",
        "model_unavailable",
        "not_found",
        "not_found_error",
        "unknown_model",
    }
)

# The orchestrator owns one mutable observer per task. Providers update it as
# soon as usage is visible, so an outer deadline can preserve billing even when
# cancellation interrupts response cleanup before complete() returns.
call_usage: ContextVar[dict[str, Any] | None] = ContextVar("call_usage", default=None)


@dataclass
class CallBudget:
    """The orchestrator's time limit for one provider call.

    Retries must not wait past `deadline` (event-loop time), which can be the
    tighter deliberation deadline rather than the per-call budget. While a
    retry waits out a retryable error, `waiting_on` holds it: a deadline that
    expires during that wait cut off no request, so it is not a billed timeout.
    """

    deadline: float | None = None
    waiting_on: Exception | None = None


call_budget: ContextVar[CallBudget | None] = ContextVar("call_budget", default=None)


_REDACTED = "[redacted]"
# Shorter values are not real credentials, and replacing them would mangle text.
_MIN_SECRET = 8


def redact(text: str, credential: ProviderCredential) -> str:
    """Remove the connection's own secrets from text shown to the user or saved.

    Error text can repeat them: HTTP clients quote an illegal header value, and
    some vendor errors echo the key or a URL that holds it. A CLI connection's
    `secret` is only the path of its binary.
    """
    if credential.mode == AuthMode.SESSION:
        return text
    values = {
        str(value).strip()
        for value in (
            credential.secret,
            credential.metadata.get("access_token"),
            credential.metadata.get("refresh_token"),
        )
        if value
    }
    forms = {
        form
        for value in values
        for form in (
            value,
            quote(value, safe=""),
            json.dumps(value)[1:-1],
            repr(value)[1:-1],
            repr(value.encode("utf-8", "replace"))[2:-1],
        )
        if len(form) >= _MIN_SECRET
    }
    for form in sorted(forms, key=len, reverse=True):
        text = text.replace(form, _REDACTED)
        # Providers cap error text, which can cut a secret at the very end.
        for size in range(min(len(form) - 1, len(text)), _MIN_SECRET - 1, -1):
            if text.endswith(form[:size]):
                text = text[:-size] + _REDACTED
                break
    return text


@dataclass(frozen=True)
class BilledAttempt:
    """Tokens one model charged for within a single provider call."""

    model: str
    input_tokens: int
    output_tokens: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


def record_usage(
    input_tokens: int,
    output_tokens: int,
    model: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    observer = call_usage.get()
    if observer is not None:
        observer.update(input_tokens=input_tokens, output_tokens=output_tokens)
        if details:
            observer["details"] = details
        if model:
            observer["model"] = model


@dataclass
class InferenceUsage:
    """Track whether a failed inference may have unreported billable usage."""

    started: bool = False
    response_received: bool = False
    has_final_usage: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    model: str | None = None
    # Set only when the token counts above, which are the sum of these, cannot
    # be priced at `model`'s rate: several models charged for one call, or only
    # one that declined and handed over to `model`.
    attempts: list[BilledAttempt] = field(default_factory=list)
    # The provider reported tokens without saying whether it charges for them.
    uncertain: bool = False

    def record(
        self,
        input_tokens: int,
        output_tokens: int,
        model: str,
        *,
        final: bool,
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.model = model if isinstance(model, str) and model.strip() else None
        self.has_final_usage = final
        record_usage(input_tokens, output_tokens, self.model, self.cost_details())

    def record_attempts(
        self, attempts: Sequence[BilledAttempt], model: str, *, uncertain: bool
    ) -> None:
        """Final usage of a call in which more than one model may have run."""
        one_rate = len(attempts) < 2 and all(item.model == model for item in attempts)
        self.attempts = [] if one_rate else list(attempts)
        self.uncertain = uncertain
        self.record(
            sum(attempt.input_tokens for attempt in attempts),
            sum(attempt.output_tokens for attempt in attempts),
            model,
            final=True,
        )

    def cost_details(self) -> dict[str, Any]:
        """`ProviderReply.raw` entries the cost estimate needs."""
        details: dict[str, Any] = {}
        if self.attempts:
            details["billed_attempts"] = [item.to_dict() for item in self.attempts]
        if self.uncertain:
            details["usage_unknown"] = True
        return details

    def error_details(self, exc: Exception) -> dict[str, Any]:
        # SDKs expose provider-specific codes under different names. Keep
        # model failures recognizable even if the human message is generic.
        details = self.cost_details()
        for field_name in ("code", "type", "status"):
            code = getattr(exc, field_name, None)
            if self.started and isinstance(code, str) and code.lower() in _MODEL_ERRORS:
                details["model_unavailable"] = True
                break
        if self._usage_unknown(exc):
            details["usage_unknown"] = True
        return details

    def _usage_unknown(self, exc: Exception) -> bool:
        if not self.started or self.has_final_usage:
            return False
        if self.response_received:
            return True

        # SDKs wrap HTTPX errors. Connection/pool failures happen before a
        # request reaches inference; read/write interruptions may occur after
        # the server has started generating and charging for the answer.
        interrupted = False
        cause: BaseException | None = exc
        seen: set[int] = set()
        while cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            if isinstance(
                cause,
                (
                    httpx.ConnectError,
                    httpx.ConnectTimeout,
                    httpx.PoolTimeout,
                    httpx.LocalProtocolError,
                    httpx.UnsupportedProtocol,
                ),
            ):
                return False
            # A decoding failure can occur inside the SDK before the caller
            # has a response object, even though inference already ran.
            interrupted |= isinstance(
                cause,
                (
                    TimeoutError,
                    httpx.TransportError,
                    httpx.DecodingError,
                    json.JSONDecodeError,
                    UnicodeDecodeError,
                ),
            ) or type(cause).__name__ in {"APITimeoutError", "APIConnectionError"}
            cause = cause.__cause__ or cause.__context__
        return interrupted


@dataclass
class CouncilMessage:
    role: str  # system | user | assistant
    content: str


@dataclass
class ProviderReply:
    provider: str
    model: str
    content: str
    latency_ms: int
    error: str | None = None
    # Token accounting. `billing` is "api" (metered, cost estimable) or
    # "subscription" (CLI reuse — usage draws from a plan, so tokens/cost are
    # not reported here). cost_usd is an estimate, or None when unpriced.
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    billing: str = "api"
    # Which deliberation round produced this reply (0 = initial answers).
    round_index: int = 0
    # True when the model stopped at the output-token limit — the text is a
    # partial answer, not a considered conclusion.
    truncated: bool = False
    raw: dict[str, Any] = field(default_factory=dict)
    # The perspective the user assigned this councilor seat, e.g. "Skeptic".
    # Set by the council, never by the provider; None for the chair.
    role: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.content)


class LLMProvider(ABC):
    id: str
    display_name: str
    default_model: str

    # Sampling parameters are deliberately absent: the seated reasoning models
    # either reject non-default temperature (Claude 4.6+, GPT-5.x with
    # reasoning) or degrade under it (Gemini 3). `effort` is the one
    # cross-vendor knob: canonical low | medium | high | max, mapped to each
    # vendor's own scale; None means the vendor default.
    @abstractmethod
    async def complete(
        self,
        messages: list[CouncilMessage],
        *,
        credential: ProviderCredential,
        model: str | None = None,
        effort: str | None = None,
    ) -> ProviderReply: ...
