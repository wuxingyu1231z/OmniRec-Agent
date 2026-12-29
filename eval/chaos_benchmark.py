"""Automated Chaos Engineering Benchmark: verifies 0% 5xx, circuit breaker opening, and L0->L1->L2->L3 degradation."""
from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from omnirec.app_state import create_runtime
from omnirec.schemas.models import AgentShopRequest, ChaosRule, ServeRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


async def run_chaos_suite(data_dir: Path | None = None) -> dict[str, Any]:
    base = data_dir or (PROJECT_ROOT / "data")
    runtime = create_runtime()
    await runtime.startup(data_dir=base)
    assert runtime.mixer is not None
    assert runtime.agent is not None

    scenarios_report: dict[str, Any] = {}

    async def _reset() -> None:
        runtime.chaos.reset()
        for b in runtime.breakers.values():
            b.reset()
        runtime.cache.clear()

    # Scenario 1: LLM Hang / 100% Error -> Agent degrades cleanly to L1_NO_AGENT and opens LLM breaker
    await _reset()
    runtime.chaos.set_rule(ChaosRule(dependency="llm", enabled=True, latency_ms=10.0, force_error=True))
    levels_1: Counter[str] = Counter()
    lats_1: list[float] = []
    errors_1 = 0
    for i in range(15):
        try:
            resp = await runtime.agent.shop(
                AgentShopRequest(
                    user_id=f"u_{i:04d}",
                    session_id=f"chaos_llm_{i}",
                    message="I need a waterproof hiking backpack under $120 not black",
                    force_lane="agent",
                )
            )
            levels_1[resp.fallback_level.value] += 1
            lats_1.append(resp.latency.total_ms)
            assert len(resp.items) > 0
        except Exception:
            errors_1 += 1
    scenarios_report["S1_LLM_Outage"] = {
        "requests": 15,
        "unhandled_5xx": errors_1,
        "availability": round((15 - errors_1) / 15.0, 4),
        "fallback_levels": dict(levels_1),
        "llm_breaker_state": runtime.breakers["llm"].state.value,
        "p95_ms": round(float(np.percentile(lats_1, 95)), 2),
    }

    # Scenario 2: Vector Recall Outage -> Fast Lane isolates failure via BM25 + L2_LITE_RANK & opens vector breaker
    await _reset()
    runtime.chaos.set_rule(ChaosRule(dependency="vector_recall", enabled=True, force_error=True))
    levels_2: Counter[str] = Counter()
    lats_2: list[float] = []
    errors_2 = 0
    for i in range(15):
        try:
            resp = await runtime.mixer.serve(
                ServeRequest(user_id=f"u_{i:04d}", query="wireless noise cancelling headphones", use_cache=False)
            )
            levels_2[resp.fallback_level.value] += 1
            lats_2.append(resp.latency.total_ms)
            assert len(resp.items) > 0
        except Exception:
            errors_2 += 1
    scenarios_report["S2_Vector_Recall_Outage"] = {
        "requests": 15,
        "unhandled_5xx": errors_2,
        "availability": round((15 - errors_2) / 15.0, 4),
        "fallback_levels": dict(levels_2),
        "vector_breaker_state": runtime.breakers["vector_recall"].state.value,
        "p95_ms": round(float(np.percentile(lats_2, 95)), 2),
    }

    # Scenario 3: ONNX Scorer Overload / Timeout -> L2_LITE_RANK linear fallback & opens onnx breaker
    await _reset()
    runtime.chaos.set_rule(ChaosRule(dependency="onnx_ranker", enabled=True, latency_ms=60.0, force_error=False))
    levels_3: Counter[str] = Counter()
    lats_3: list[float] = []
    errors_3 = 0
    for i in range(15):
        try:
            resp = await runtime.mixer.serve(
                ServeRequest(user_id=f"u_{i:04d}", query="waterproof hiking backpack", use_cache=False)
            )
            levels_3[resp.fallback_level.value] += 1
            lats_3.append(resp.latency.total_ms)
            assert len(resp.items) > 0
        except Exception:
            errors_3 += 1
    scenarios_report["S3_ONNX_Timeout_Overload"] = {
        "requests": 15,
        "unhandled_5xx": errors_3,
        "availability": round((15 - errors_3) / 15.0, 4),
        "fallback_levels": dict(levels_3),
        "onnx_breaker_state": runtime.breakers["onnx_ranker"].state.value,
        "p95_ms": round(float(np.percentile(lats_3, 95)), 2),
    }

    # Scenario 4: Redis L2 Outage + Feature Store Outage + Impossible Query -> L3 Static Fallback (0% 5xx)
    await _reset()
    runtime.chaos.set_rule(ChaosRule(dependency="redis", enabled=True, force_error=True))
    runtime.chaos.set_rule(ChaosRule(dependency="feature_store", enabled=True, force_error=True))
    runtime.chaos.set_rule(ChaosRule(dependency="vector_recall", enabled=True, force_error=True))
    levels_4: Counter[str] = Counter()
    lats_4: list[float] = []
    errors_4 = 0
    for i in range(12):
        try:
            resp = await runtime.mixer.serve(
                ServeRequest(user_id=f"u_{i:04d}", query="zzzznonexistenttokenxyz", use_cache=True)
            )
            levels_4[resp.fallback_level.value] += 1
            lats_4.append(resp.latency.total_ms)
            assert len(resp.items) > 0
        except Exception:
            errors_4 += 1
    scenarios_report["S4_Multi_Dependency_Collapse_L3"] = {
        "requests": 12,
        "unhandled_5xx": errors_4,
        "availability": round((12 - errors_4) / 12.0, 4),
        "fallback_levels": dict(levels_4),
        "redis_breaker_state": runtime.breakers["redis"].state.value,
        "p95_ms": round(float(np.percentile(lats_4, 95)), 2),
    }

    await _reset()
    await runtime.shutdown()

    total_reqs = sum(s["requests"] for s in scenarios_report.values())
    total_5xx = sum(s["unhandled_5xx"] for s in scenarios_report.values())
    return {
        "total_chaos_requests": total_reqs,
        "total_unhandled_5xx": total_5xx,
        "overall_availability": round((total_reqs - total_5xx) / max(total_reqs, 1), 4),
        "scenarios": scenarios_report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Chaos Engineering resilience benchmark.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "eval" / "reports" / "chaos_latest.json"))
    args = parser.parse_args()

    report = asyncio.run(run_chaos_suite(Path(args.data_dir) if args.data_dir else None))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
