"""Reproducible Async High-Concurrency Mixed-Traffic Load Benchmark (20 / 60 / 120 concurrency).

Runs against the full FastAPI ASGI stack (middleware, Pydantic validation, SearchRecMixer,
MultiLevelCache + Singleflight, ONNX Runtime, and LangGraph CommerceRecAgent) with:
  - 70% Fast Lane head search (50% hot cache / 50% cold users)
  - 20% Personalized feed + real-time feedback
  - 10% Slow Lane multi-constraint shopping Agent
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from httpx import ASGITransport, AsyncClient

from omnirec.main import create_app

PROJECT_ROOT = Path(__file__).resolve().parents[1]

HEAD_QUERIES = [
    "wireless noise cancelling headphones",
    "waterproof hiking backpack",
    "mechanical wireless keyboard",
    "HEPA air purifier",
    "non-slip yoga mat",
    "cast iron skillet",
    "bluetooth earbuds",
    "ergonomic vertical mouse",
]

COMPLEX_AGENT_QUERIES = [
    "I need a durable waterproof hiking backpack under $120 not black for 2-day trip",
    "Recommend wireless noise cancelling headphones under $150 not red for travel",
    "Best ergonomic mechanical keyboard under $130 without white for office",
    "Suggest a whisper quiet HEPA air purifier under $160 for bedroom",
]


async def _run_level(client: AsyncClient, concurrency: int, total_requests: int, seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed + concurrency)
    sem = asyncio.Semaphore(concurrency)
    latencies_ms: list[float] = []
    fast_lats: list[float] = []
    agent_lats: list[float] = []
    cache_hits: Counter[str] = Counter()
    fallback_levels: Counter[str] = Counter()
    errors = 0

    work_items: list[tuple[str, str, dict[str, Any]]] = []
    for i in range(total_requests):
        r = rng.random()
        uid = f"u_{rng.randint(0, 199):04d}"
        if r < 0.70:
            hot_uid = "u_0001" if rng.random() < 0.55 else uid
            q = rng.choice(HEAD_QUERIES)
            work_items.append(
                ("fast", "/v1/recsys/serve", {"user_id": hot_uid, "query": q, "top_k": 10, "enable_ads": True, "enable_mmr": True})
            )
        elif r < 0.90:
            work_items.append(
                ("feed", "/v1/recsys/serve", {"user_id": uid, "query": "", "top_k": 10, "enable_ads": True})
            )
        else:
            q = rng.choice(COMPLEX_AGENT_QUERIES)
            work_items.append(
                ("agent", "/v1/agent/shop", {"user_id": uid, "session_id": f"load_s_{i % 40}", "message": q, "top_k": 6})
            )

    async def _one(kind: str, path: str, payload: dict[str, Any]) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                resp = await client.post(path, json=payload)
                dt = (time.perf_counter() - t0) * 1000.0
                if resp.status_code != 200:
                    errors += 1
                    return
                body = resp.json()
                latencies_ms.append(dt)
                if kind == "agent":
                    agent_lats.append(dt)
                else:
                    fast_lats.append(dt)
                    cache_hits[body.get("cache_hit", "miss")] += 1
                fallback_levels[body.get("fallback_level", "unknown")] += 1
            except Exception:
                errors += 1

    t_start = time.perf_counter()
    await asyncio.gather(*[_one(k, p, pl) for k, p, pl in work_items])
    wall_sec = max(time.perf_counter() - t_start, 1e-6)

    total_fast = sum(cache_hits.values())
    hit_ratio = (total_fast - cache_hits.get("miss", 0)) / max(total_fast, 1)
    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "errors": errors,
        "error_rate": round(errors / max(total_requests, 1), 4),
        "wall_seconds": round(wall_sec, 3),
        "throughput_qps": round((total_requests - errors) / wall_sec, 2),
        "overall_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
        "overall_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        "overall_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else 0.0,
        "fast_lane_p95_ms": round(float(np.percentile(fast_lats, 95)), 2) if fast_lats else 0.0,
        "fast_lane_p99_ms": round(float(np.percentile(fast_lats, 99)), 2) if fast_lats else 0.0,
        "slow_agent_p95_ms": round(float(np.percentile(agent_lats, 95)), 2) if agent_lats else 0.0,
        "cache_hit_breakdown": dict(cache_hits),
        "effective_cache_plus_sf_hit_ratio": round(hit_ratio, 4),
        "fallback_levels": dict(fallback_levels),
    }


async def run_benchmark(data_dir: Path | None = None, requests_per_level: int = 300) -> dict[str, Any]:
    app = create_app(data_dir=data_dir)
    results: list[dict[str, Any]] = []
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://benchmark") as client:
            # Warmup
            await client.post("/v1/recsys/serve", json={"user_id": "u_0001", "query": HEAD_QUERIES[0], "top_k": 10})
            for conc in (20, 60, 120):
                app.state.runtime.cache.clear()
                res = await _run_level(client, concurrency=conc, total_requests=requests_per_level)
                results.append(res)
            ops = (await client.get("/v1/ops/status")).json()
    return {
        "workload_mix": "70% FastLane Head Search / 20% Personalized Feed / 10% SlowLane Agent (rule LLM mode)",
        "levels": results,
        "final_ops_snapshot": ops,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run tiered concurrency load benchmark.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "eval" / "reports" / "concurrency_latest.json"))
    args = parser.parse_args()

    report = asyncio.run(run_benchmark(Path(args.data_dir) if args.data_dir else None, requests_per_level=args.requests))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
