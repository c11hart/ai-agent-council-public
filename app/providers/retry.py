from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx

from app.providers import call_budget

T = TypeVar("T")
_RETRYABLE_STATUS = {429, 500, 502, 503, 504, 529}


def _status_of(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    code = getattr(getattr(exc, "response", None), "status_code", None)
    return code if isinstance(code, int) else None


def is_retryable(exc: Exception) -> bool:
    # The SDK can raise APIConnectionError even when decoding an HTTP 200.
    # Require positive evidence of a failed connection setup. Never infer
    # that from an unrelated exception active in the caller (__context__).
    connection = exc.__cause__ if type(exc).__name__ == "APIConnectionError" else exc
    if _status_of(exc) not in _RETRYABLE_STATUS and not isinstance(
        connection, httpx.ConnectError
    ):
        return False
    cause: BaseException | None = exc
    seen: set[int] = set()
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        if (
            isinstance(cause, (TimeoutError, httpx.TimeoutException))
            or type(cause).__name__ == "APITimeoutError"
            or (
                isinstance(cause, httpx.RequestError)
                and not isinstance(cause, httpx.ConnectError)
            )
        ):
            return False
        cause = cause.__cause__ or cause.__context__
    return True


def _retry_after(exc: Exception) -> float | None:
    headers = getattr(getattr(exc, "response", None), "headers", {})
    value = headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


async def with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
    timeout_seconds: float = 240.0,
) -> T:
    """Bound all attempts and waits by one per-call wall-clock deadline, and by
    the orchestrator's deadline for the call when that comes first."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    budget = call_budget.get()
    if budget is not None and budget.deadline is not None:
        deadline = min(deadline, budget.deadline)
    async with asyncio.timeout(timeout_seconds):
        for attempt in range(max_attempts):
            try:
                return await fn()
            except Exception as exc:
                if attempt == max_attempts - 1 or not is_retryable(exc):
                    raise
                delay = _retry_after(exc)
                if delay is None:
                    delay = min(base_delay * (2**attempt), max_delay) + random.uniform(
                        0, 0.5
                    )
                # No attempt can follow a wait that reaches the deadline, so
                # report this error rather than sleeping into a timeout.
                if delay >= deadline - loop.time():
                    raise
                if budget is not None:
                    # Left set if the deadline cancels the wait.
                    budget.waiting_on = exc
                await asyncio.sleep(delay)
                if budget is not None:
                    budget.waiting_on = None
    raise AssertionError("unreachable")
