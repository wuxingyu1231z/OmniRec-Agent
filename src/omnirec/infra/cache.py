"""Multi-level Cache (L1 TTLCache + L2 Redis/Memory) with Singleflight, Jitter TTL, and Negative Caching."""
from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from typing import Any, Awaitable, Callable, Literal

from cachetools import TTLCache

from omnirec.infra.chaos import ChaosController
from omnirec.infra.circuit_breaker import CircuitBreaker

CacheHitKind = Literal["miss", "l1", "l2", "singleflight", "negative"]
NEGATIVE_SENTINEL = "__OMNIREC_NEGATIVE__"


class MultiLevelCache:
    """Production-style L1/L2 cache with anti-breakdown (Singleflight), anti-avalanche (Jitter), and anti-penetration."""

    def __init__(
        self,
        l1_max_size: int = 4096,
        l1_ttl_seconds: float = 30.0,
        l2_ttl_seconds: float = 120.0,
        negative_ttl_seconds: float = 10.0,
        ttl_jitter_ratio: float = 0.15,
        redis_url: str = "",
        chaos: ChaosController | None = None,
        redis_breaker: CircuitBreaker | None = None,
    ) -> None:
        self._l1: TTLCache[str, tuple[float, Any]] = TTLCache(maxsize=l1_max_size, ttl=max(l1_ttl_seconds * 1.5, 5.0))
        self._l2_mem: dict[str, tuple[float, str]] = {}
        self.l1_ttl_seconds = l1_ttl_seconds
        self.l2_ttl_seconds = l2_ttl_seconds
        self.negative_ttl_seconds = negative_ttl_seconds
        self.ttl_jitter_ratio = ttl_jitter_ratio
        self.redis_url = redis_url
        self._redis: Any = None
        self.chaos = chaos
        self.redis_breaker = redis_breaker

        # Singleflight in-flight registry
        self._inflight: dict[str, asyncio.Future[Any]] = {}
        self._sf_lock = asyncio.Lock()

        # Stats
        self.stats: dict[str, int] = {
            "l1_hits": 0,
            "l2_hits": 0,
            "singleflight_coalesced": 0,
            "negative_hits": 0,
            "misses": 0,
            "l2_errors": 0,
        }

    async def initialize(self) -> None:
        if self.redis_url:
            try:
                import redis.asyncio as aioredis

                client = aioredis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.3)
                await client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.close()
            self._redis = None

    @staticmethod
    def build_key(namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()
        return f"omnirec:{namespace}:{digest}"

    def _jittered_ttl(self, base_ttl: float) -> float:
        factor = 1.0 + random.uniform(-self.ttl_jitter_ratio, self.ttl_jitter_ratio)
        return max(1.0, base_ttl * factor)

    def _l1_get(self, key: str) -> tuple[bool, Any]:
        entry = self._l1.get(key)
        if entry is None:
            return False, None
        expires_at, val = entry
        if time.monotonic() >= expires_at:
            self._l1.pop(key, None)
            return False, None
        return True, val

    def _l1_set(self, key: str, value: Any, ttl_seconds: float) -> None:
        self._l1[key] = (time.monotonic() + self._jittered_ttl(ttl_seconds), value)

    async def _l2_get(self, key: str) -> tuple[bool, Any]:
        async def _read() -> tuple[bool, Any]:
            if self.chaos:
                await self.chaos.maybe_inject("redis")
            if self._redis is not None:
                raw = await self._redis.get(key)
                if raw is None:
                    return False, None
                return True, json.loads(raw)
            entry = self._l2_mem.get(key)
            if entry is None:
                return False, None
            exp, raw = entry
            if time.monotonic() >= exp:
                self._l2_mem.pop(key, None)
                return False, None
            return True, json.loads(raw)

        try:
            if self.redis_breaker is not None:
                return await self.redis_breaker.call(_read, timeout_ms=20.0)
            return await _read()
        except Exception:
            self.stats["l2_errors"] += 1
            return False, None

    async def _l2_set(self, key: str, value: Any, ttl_seconds: float) -> None:
        serialized = json.dumps(value, ensure_ascii=False)
        ttl = self._jittered_ttl(ttl_seconds)

        async def _write() -> None:
            if self.chaos:
                await self.chaos.maybe_inject("redis")
            if self._redis is not None:
                await self._redis.set(key, serialized, ex=int(max(1, round(ttl))))
            else:
                if len(self._l2_mem) > 20000:
                    self._l2_mem.clear()
                self._l2_mem[key] = (time.monotonic() + ttl, serialized)

        try:
            if self.redis_breaker is not None:
                await self.redis_breaker.call(_write, timeout_ms=20.0)
            else:
                await _write()
        except Exception:
            self.stats["l2_errors"] += 1

    async def get_or_compute(
        self,
        key: str,
        compute_fn: Callable[[], Awaitable[Any]],
        is_empty_fn: Callable[[Any], bool] | None = None,
    ) -> tuple[Any, CacheHitKind]:
        # 1. L1 local cache
        hit, val = self._l1_get(key)
        if hit:
            if val == NEGATIVE_SENTINEL:
                self.stats["negative_hits"] += 1
                return None, "negative"
            self.stats["l1_hits"] += 1
            return val, "l1"

        # 2. L2 shared cache (Redis or in-memory fallback)
        hit, val = await self._l2_get(key)
        if hit:
            if val == NEGATIVE_SENTINEL:
                self._l1_set(key, NEGATIVE_SENTINEL, self.negative_ttl_seconds)
                self.stats["negative_hits"] += 1
                return None, "negative"
            self._l1_set(key, val, self.l1_ttl_seconds)
            self.stats["l2_hits"] += 1
            return val, "l2"

        # 3. Singleflight anti-breakdown coalescing
        is_leader = False
        async with self._sf_lock:
            fut = self._inflight.get(key)
            if fut is None:
                loop = asyncio.get_running_loop()
                fut = loop.create_future()
                self._inflight[key] = fut
                is_leader = True

        if not is_leader:
            result = await asyncio.shield(fut)
            self.stats["singleflight_coalesced"] += 1
            return result, "singleflight"

        self.stats["misses"] += 1
        try:
            result = await compute_fn()
            empty = is_empty_fn(result) if is_empty_fn else (result is None)
            if empty:
                self._l1_set(key, NEGATIVE_SENTINEL, self.negative_ttl_seconds)
                await self._l2_set(key, NEGATIVE_SENTINEL, self.negative_ttl_seconds)
            else:
                self._l1_set(key, result, self.l1_ttl_seconds)
                await self._l2_set(key, result, self.l2_ttl_seconds)
            if not fut.done():
                fut.set_result(result)
            return result, "miss"
        except Exception as exc:
            if not fut.done():
                fut.set_exception(exc)
            raise
        finally:
            async with self._sf_lock:
                self._inflight.pop(key, None)

    def clear(self) -> None:
        self._l1.clear()
        self._l2_mem.clear()
