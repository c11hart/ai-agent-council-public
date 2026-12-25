from __future__ import annotations

import json
import math
import re
from datetime import UTC, date, datetime

from app.config import DATA_DIR
from app.model_catalog import MODELS

# USD per 1M tokens (input, output). Display estimates ignore cache discounts.
# Override per-model via data/pricing.json:
#   {"grok-4.7": [2.0, 6.0], "some-model": [1.5, 9.0]}
_DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    **{model.id: model.rate for models in MODELS.values() for model in models},
    # Older seats, custom lists and provider fallbacks.
    "claude-fable-5-1": (10.0, 50.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "gpt-6.1-sol": (2.0, 10.0),
    "gpt-6-astra": (10.0, 50.0),
    "gpt-6-sol": (2.0, 10.0),
    "gpt-5.6-terra": (2.0, 12.0),
    "gpt-5.6-sol": (4.0, 20.0),
    "gpt-5.6-luna": (0.20, 1.20),
    "gemini-3.1-pro-preview": (2.0, 12.0),
    "gemini-3.1-pro": (2.0, 12.0),
    # Introductory rate through 2026-12-31 — see _PRICE_CHANGES.
    "gemini-3.8-flash": (0.75, 3.75),
    "grok-4.5": (2.0, 6.0),
}

# First input token count at which the higher rates apply to the whole request.
_LONG_CONTEXT: dict[str, tuple[int, tuple[float, float]]] = {
    "claude-haiku-5-5": (100_001, (0.50, 2.50)),
    "gpt-6.3-astra": (272_001, (16.0, 60.0)),
    "gpt-6.2-sol": (272_001, (4.0, 15.0)),
    "gpt-6.1-terra": (272_001, (2.0, 7.50)),
    "gpt-6-luna": (272_001, (0.20, 0.75)),
    "grok-4.7": (200_000, (4.0, 12.0)),
}

# Announced list-price changes: model -> [(first UTC day in effect, rate)], in
# date order. Lets a launch/introductory price expire on schedule instead of
# silently under-reporting cost afterwards.
_PRICE_CHANGES: dict[str, list[tuple[date, tuple[float, float]]]] = {
    "gemini-3.8-flash": [(date(2027, 1, 1), (1.50, 7.50))],
    # Promotion announced through November 21, 2026, inclusive.
    "gpt-5.6-sol": [(date(2026, 11, 22), (5.0, 30.0))],
}


def _load_overrides() -> dict[str, tuple[float, float]]:
    path = DATA_DIR / "pricing.json"
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text("utf-8"))
    except (ValueError, OSError):
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, tuple[float, float]] = {}
    for model, rate in raw.items():
        if not isinstance(rate, (list, tuple)) or len(rate) != 2:
            continue
        try:
            parsed = (float(rate[0]), float(rate[1]))
            if any(isinstance(n, bool) for n in rate) or not all(
                math.isfinite(n) and n >= 0 for n in parsed
            ):
                continue
            out[str(model)] = parsed
        except (TypeError, ValueError, OverflowError, IndexError, KeyError):
            continue
    return out


# Dated snapshot IDs that providers report as the served model (OpenAI's
# "gpt-6-sol-2026-08-06", Anthropic's "-20260806") bill at their alias's rate.
_SNAPSHOT_SUFFIX = re.compile(r"-(?:\d{4}-\d{2}-\d{2}|\d{8})$")


def rate_for(
    model: str, *, on: date | None = None, input_tokens: int = 0
) -> tuple[float, float] | None:
    """(input_per_mtok, output_per_mtok) USD, or None if the model is unpriced.

    `on` is the UTC date the rate applies to (default: today). A user override
    in data/pricing.json always wins over the built-in schedule. An exact ID is
    priced first, then the same ID without a dated snapshot suffix.
    """
    overrides = _load_overrides()
    today = on or datetime.now(UTC).date()
    for key in dict.fromkeys((model, _SNAPSHOT_SUFFIX.sub("", model))):
        override = overrides.get(key)
        if override is not None:
            return override
        long_context = _LONG_CONTEXT.get(key)
        if long_context and input_tokens >= long_context[0]:
            return long_context[1]
        rate = _DEFAULT_PRICING.get(key)
        for effective, scheduled in _PRICE_CHANGES.get(key, ()):
            if today >= effective:
                rate = scheduled
        if rate is not None:
            return rate
    return None


def estimate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    fallback_model: str | None = None,
) -> float | None:
    """Estimate USD using the requested rate only for an unlisted served ID."""
    rate = rate_for(model, input_tokens=input_tokens)
    if rate is None and fallback_model and fallback_model != model:
        rate = rate_for(fallback_model, input_tokens=input_tokens)
    if rate is None:
        return None
    inp, outp = rate
    try:
        estimate = (input_tokens * inp + output_tokens * outp) / 1_000_000
    except OverflowError:
        return None
    # A finite override can still overflow when multiplied by token counts.
    return round(estimate, 6) if math.isfinite(estimate) else None
