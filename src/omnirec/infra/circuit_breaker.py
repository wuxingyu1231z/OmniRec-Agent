"""Sliding-window Circuit Breaker & Bulkhead concurrency limiter."""
from __future__ import annotations

import asyncio
import time
from collections import deque
from enum import Enum
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """Raised immediately when circuit breaker is open (fast-fail)."""


class BulkheadRejectedError(RuntimeError):
    """Raised when dependency concurrency bulkhead is saturated."""


class CircuitBreaker:
    """Async-safe sliding-window circuit breaker with half-open probe."""

    def __init__(
        self,
        name: str,
        window_size: int = 20,
        min_calls: int = 8,
        failure_rate_threshold: float = 0.5,
        recovery_timeout_seconds: float = 15.0,
        half_open_max_calls: int = 3,
        max_concurrency: int = 64,
    ) -> None:
        self.name = name
        self.window_size = window_size
        self.min_calls = min_calls
        self.failure_rate_threshold = failure_rate_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self.half_open_max_calls = half_open_max_calls

        self._state = BreakerState.CLOSED
        self._outcomes: deque[bool] = deque(maxlen=window_size)
        self._opened_at: float = 0.0
        self._half_open_calls: int = 0
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._lock = asyncio.Lock()

    @property
    def state(self) -> BreakerState:
        if self._state == BreakerState.OPEN:
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_seconds:
                return BreakerState.HALF_OPEN
        return self._state

    @property
    def failure_rate(self) -> float:
        if not self._outcomes:
            return 0.0
        failures = sum(1 for ok in self._outcomes if not ok)
        return failures / len(self._outcomes)

    def snapshot(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_rate": round(self.failure_rate, 4),
            "sample_count": len(self._outcomes),
        }

    def reset(self) -> None:
        self._state = BreakerState.CLOSED
        self._outcomes.clear()
        self._opened_at = 0.0
        self._half_open_calls = 0

    async def _before_call(self) -> None:
        async with self._lock:
            now = time.monotonic()
            if self._state == BreakerState.OPEN:
                if (now - self._opened_at) >= self.recovery_timeout_seconds:
                    self._state = BreakerState.HALF_OPEN
                    self._half_open_calls = 0
                else:
                    raise CircuitOpenError(f"Circuit breaker '{self.name}' is OPEN")

            if self._state == BreakerState.HALF_OPEN:
                if self._half_open_calls >= self.half_open_max_calls:
                    raise CircuitOpenError(f"Circuit breaker '{self.name}' HALF_OPEN probes exhausted")
                self._half_open_calls += 1

    async def _record(self, success: bool) -> None:
        async with self._lock:
            if self._state == BreakerState.HALF_OPEN:
                if success:
                    self._state = BreakerState.CLOSED
                    self._outcomes.clear()
                    self._half_open_calls = 0
                else:
                    self._state = BreakerState.OPEN
                    self._opened_at = time.monotonic()
                    self._half_open_calls = 0
                return

            self._outcomes.append(success)
            if len(self._outcomes) >= self.min_calls and self.failure_rate >= self.failure_rate_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()

    async def call(
        self,
        coro_fn: Callable[[], Awaitable[T]],
        timeout_ms: float | None = None,
    ) -> T:
        await self._before_call()
        if self._semaphore.locked() and getattr(self._semaphore, "_value", 1) <= 0:
            # Allow tiny wait for bulkhead release before fast rejection
            try:
                await asyncio.wait_for(self._semaphore.acquire(), timeout=0.005)
            except TimeoutError as exc:
                await self._record(False)
                raise BulkheadRejectedError(f"Bulkhead '{self.name}' saturated") from exc
        else:
            await self._semaphore.acquire()

        try:
            if timeout_ms is not None and timeout_ms > 0:
                res = await asyncio.wait_for(coro_fn(), timeout=timeout_ms / 1000.0)
            else:
                res = await coro_fn()
            await self._record(True)
            return res
        except Exception:
            await self._record(False)
            raise
        finally:
            self._semaphore.release()
