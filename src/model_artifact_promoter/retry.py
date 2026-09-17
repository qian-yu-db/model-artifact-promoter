from dataclasses import dataclass
import math
import random
import time
from typing import Callable, TypeVar

import requests


T = TypeVar("T")
TRANSIENT_HTTP_STATUSES = frozenset({429, 500, 502, 503, 504})


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 5
    max_elapsed_seconds: float = 60
    base_delay: float = 0.5
    max_delay: float = 8

    def __post_init__(self) -> None:
        if not isinstance(self.max_attempts, int) or isinstance(self.max_attempts, bool):
            raise ValueError("max_attempts must be an integer")
        for field_name in ("max_elapsed_seconds", "base_delay", "max_delay"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{field_name} must be a finite number")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(f"{field_name} must be a finite number")
        if self.max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        if self.max_elapsed_seconds <= 0:
            raise ValueError("max_elapsed_seconds must be positive")
        if self.base_delay < 0:
            raise ValueError("base_delay must be nonnegative")
        if self.max_delay < 0:
            raise ValueError("max_delay must be nonnegative")
        if self.max_delay < self.base_delay:
            raise ValueError("max_delay must be at least base_delay")


DEFAULT_RETRY_POLICY = RetryPolicy()


def _status_code(exc: Exception) -> int | None:
    getter = getattr(exc, "get_http_status_code", None)
    if callable(getter):
        return getter()
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    return getattr(getattr(exc, "response", None), "status_code", None)


def is_transient_exception(exc: Exception) -> bool:
    if isinstance(exc, (requests.ConnectionError, requests.Timeout)):
        return True
    return _status_code(exc) in TRANSIENT_HTTP_STATUSES


def call_with_retry(
    operation: Callable[[], T],
    *,
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    sleep: Callable[[float], None] = time.sleep,
    monotonic: Callable[[], float] = time.monotonic,
    random_value: Callable[[], float] = random.random,
) -> T:
    """Retry a read, transfer, or idempotent never-create operation.

    Callers must not use this helper for resource creation or any mutation whose
    outcome cannot be safely repeated or reconciled. ``max_delay`` caps the
    exponential delay including jitter; an explicit server ``Retry-After`` may
    require a longer delay, still subject to the elapsed-time budget.
    """
    started = monotonic()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()
        except Exception as exc:
            elapsed = monotonic() - started
            if not is_transient_exception(exc) or attempt == policy.max_attempts:
                raise
            delay = min(
                policy.base_delay
                * (2 ** (attempt - 1))
                * (1 + 0.2 * random_value()),
                policy.max_delay,
            )
            response = getattr(exc, "response", None)
            headers = getattr(response, "headers", {}) or {}
            if headers.get("Retry-After") is not None:
                delay = max(delay, float(headers["Retry-After"]))
            if elapsed + delay > policy.max_elapsed_seconds:
                raise
            sleep(delay)
    raise AssertionError("retry loop exited unexpectedly")
