"""Represent provider data and validation errors as UTF-8, strict JSON."""

from __future__ import annotations

import json
import math
from typing import Any


def safe_json(value: Any, *, diagnostic: bool = False) -> Any:
    """Keep valid text intact and show an invalid UTF-16 unit as its escape.

    JSON decoders can accept lone surrogates in strings and keys, even though
    the resulting text cannot be encoded as UTF-8. Nonfinite numbers have no
    JSON representation either. Treat them as unknown in results, but identify
    the rejected value in validation messages.
    """
    if isinstance(value, str):
        if value.isascii():
            return value
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, float) and not math.isfinite(value):
        return json.dumps(value) if diagnostic else None
    if isinstance(value, dict):
        return {
            safe_json(key, diagnostic=diagnostic): safe_json(
                item, diagnostic=diagnostic
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [safe_json(item, diagnostic=diagnostic) for item in value]
    return value
