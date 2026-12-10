"""Rate limiting, retries and circuit breaking. Clocks and sleeps are injectable so the
behaviour can be tested exactly, without waiting."""

from __future__ import annotations

import random
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from .providers import ProviderError


class TokenBucket:
    """`rate` requests per minute, refilled continuously, bursting up to `burst`."""

    def __init__(self, rpm: int, burst: int | None = None, clock: Callable[[], float] = time.monotonic, sleep=time.sleep):
        self.rate = rpm / 60.0
        self.capacity = float(burst or max(1, min(rpm, 5)))
        self.tokens = self.capacity
        self.clock, self.sleep = clock, sleep
        self.last = clock()
        self.lock = threading.Lock()

    def _refill(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now

    def acquire(self, timeout_s: float = 300.0) -> float:
        """Block until a request may be sent; return the seconds waited. Raises TimeoutError."""
        if self.rate <= 0:
            return 0.0
        waited = 0.0
        while True:
            with self.lock:
                self._refill()
                if self.tokens >= 1:
                    self.tokens -= 1
                    return waited
                delay = (1 - self.tokens) / self.rate
            if waited + delay > timeout_s:
                raise TimeoutError(f"rate limit: no slot within {timeout_s:.0f}s")
            self.sleep(delay)
            waited += delay


class CircuitBreaker:
    """Closed -> open when the failure rate over the last `window` calls reaches `failure_rate`
    (with at least `min_calls`); open -> half-open after `cooldown_s`, when a single probe is let
    through; the probe's result closes or re-opens the circuit."""

    def __init__(self, window=20, min_calls=5, failure_rate=0.5, cooldown_s=30.0, clock: Callable[[], float] = time.monotonic):
        self.window, self.min_calls, self.failure_rate, self.cooldown_s = window, min_calls, failure_rate, cooldown_s
        self.clock = clock
        self.results: deque[bool] = deque(maxlen=window)
        self.state = "closed"
        self.opened_at = 0.0
        self.probing = False
        self.lock = threading.Lock()
        self.transitions: list[tuple[float, str]] = []

    def _set(self, state: str) -> None:
        self.state = state
        self.transitions.append((self.clock(), state))

    def allow(self) -> bool:
        with self.lock:
            if self.state == "closed":
                return True
            if self.state == "open" and self.clock() - self.opened_at >= self.cooldown_s:
                self._set("half_open")
                self.probing = False
            if self.state == "half_open" and not self.probing:
                self.probing = True
                return True
            return False

    def record(self, ok: bool) -> None:
        with self.lock:
            if self.state == "half_open":
                self.probing = False
                if ok:
                    self.results.clear()
                    self._set("closed")
                else:
                    self.opened_at = self.clock()
                    self._set("open")
                return
            if self.state == "open":
                return
            self.results.append(ok)
            fails = self.results.count(False)
            if len(self.results) >= self.min_calls and fails / len(self.results) >= self.failure_rate:
                self.opened_at = self.clock()
                self._set("open")


@dataclass
class RetryPolicy:
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0

    def delay(self, attempt: int, rng: random.Random, retry_after: float | None = None) -> float:
        """Exponential backoff with full jitter; a provider's own retry-after is respected."""
        cap = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        d = rng.uniform(0, cap)
        return max(d, min(retry_after, self.max_delay_s)) if retry_after else d


def call_with_retry(fn: Callable[[], object], policy: RetryPolicy, on_attempt=None, sleep=time.sleep, rng: random.Random | None = None):
    """Call `fn` until it succeeds, fails with a non-retryable error, or attempts run out.

    `on_attempt(ok, error)` is called after every attempt (used to feed the circuit breaker).
    Returns (result, attempts). Re-raises the last error."""
    rng = rng or random.Random()
    for attempt in range(1, policy.max_attempts + 1):
        try:
            out = fn()
        except ProviderError as e:
            if on_attempt:
                on_attempt(False, e)
            if not e.retryable or attempt == policy.max_attempts:
                e.attempts = attempt
                raise
            sleep(policy.delay(attempt, rng, e.retry_after))
            continue
        if on_attempt:
            on_attempt(True, None)
        return out, attempt
    raise AssertionError("unreachable")
