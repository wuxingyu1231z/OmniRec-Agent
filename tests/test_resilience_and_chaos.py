"""Tests for Singleflight anti-breakdown, Circuit Breaker transitions, and L0->L1->L2->L3 Chaos Fallback."""
from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from omnirec.app_state import create_runtime
from omnirec.infra.cache import MultiLevelCache
from omnirec.infra.circuit_breaker import BreakerState, CircuitBreaker
from omnirec.schemas.models import AgentShopRequest, ChaosRule, FallbackLevel, ServeRequest


@pytest.mark.asyncio
async def test_singleflight_coalesces_concurrent_requests() -> None:
    cache = MultiLevelCache(l1_ttl_seconds=30.0, l2_ttl_seconds=60.0)
    compute_calls = 0

    async def slow_compute() -> dict[str, int]:
        nonlocal compute_calls
        compute_calls += 1
        await asyncio.sleep(0.05)
        return {"value": 42}

    results = await asyncio.gather(*[cache.get_or_compute("hot:key", slow_compute) for _ in range(12)])
    assert compute_calls == 1
    hit_kinds = [k for _, k in results]
    assert hit_kinds.count("miss") == 1
    assert hit_kinds.count("singleflight") == 11
    assert cache.stats["singleflight_coalesced"] == 11


@pytest.mark.asyncio
async def test_circuit_breaker_opens_and_recovers() -> None:
    brk = CircuitBreaker("test_dep", window_size=10, min_calls=4, failure_rate_threshold=0.5, recovery_timeout_seconds=0.1)

    async def fail() -> None:
        raise RuntimeError("boom")

    async def succeed() -> str:
        return "ok"

    for _ in range(4):
        with pytest.raises(RuntimeError):
            await brk.call(fail)
    assert brk.state == BreakerState.OPEN

    await asyncio.sleep(0.12)
    assert brk.state == BreakerState.HALF_OPEN
    assert await brk.call(succeed) == "ok"
    assert brk.state == BreakerState.CLOSED


@pytest.mark.asyncio
async def test_four_level_graceful_degradation_zero_5xx(test_data_dir: Path) -> None:
    runtime = create_runtime()
    await runtime.startup(data_dir=test_data_dir)
    assert runtime.mixer is not None and runtime.agent is not None

    # L1: LLM fails -> Agent still returns real Fast-Lane items cleanly
    runtime.chaos.set_rule(ChaosRule(dependency="llm", enabled=True, force_error=True))
    r_l1 = await runtime.agent.shop(
        AgentShopRequest(user_id="u_0001", session_id="s_l1", message="recommend hiking backpack under $130 not black", force_lane="agent")
    )
    assert r_l1.fallback_level == FallbackLevel.L1_NO_AGENT
    assert len(r_l1.items) > 0

    # L2: ONNX scorer fails -> Fast-Lane falls back to lite linear scorer
    runtime.chaos.reset()
    runtime.chaos.set_rule(ChaosRule(dependency="onnx_ranker", enabled=True, force_error=True))
    r_l2 = await runtime.mixer.serve(ServeRequest(user_id="u_0001", query="wireless headphones", use_cache=False))
    assert r_l2.fallback_level == FallbackLevel.L2_LITE_RANK
    assert len(r_l2.items) > 0

    # L3: Everything broken + nonexistent query -> Static hot pool returns safely
    runtime.chaos.set_rule(ChaosRule(dependency="vector_recall", enabled=True, force_error=True))
    runtime.chaos.set_rule(ChaosRule(dependency="feature_store", enabled=True, force_error=True))
    r_l3 = await runtime.mixer.serve(ServeRequest(user_id="u_0001", query="qqqzzznothingmatch", use_cache=False))
    assert r_l3.fallback_level == FallbackLevel.L3_STATIC_FALLBACK
    assert len(r_l3.items) > 0

    await runtime.shutdown()
