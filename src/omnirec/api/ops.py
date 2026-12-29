from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from omnirec.schemas.models import ChaosRule

router = APIRouter(tags=["Observability & Chaos"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    if not runtime.ready:
        raise HTTPException(status_code=503, detail="Runtime not ready")
    return {
        "status": "ready",
        "catalog_size": len(runtime.products_map),
        "breakers": {k: v.snapshot() for k, v in runtime.breakers.items()},
        "cache_stats": dict(runtime.cache.stats),
    }


@router.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/v1/ops/status")
async def ops_status(request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    return {
        "ready": runtime.ready,
        "breakers": {k: v.snapshot() for k, v in runtime.breakers.items()},
        "cache_stats": dict(runtime.cache.stats),
        "chaos": runtime.chaos.snapshot(),
    }


@router.post("/v1/ops/chaos")
async def configure_chaos(rule: ChaosRule, request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    if not runtime.settings.app.enable_chaos_api:
        raise HTTPException(status_code=403, detail="Chaos API is disabled")
    snapshot = runtime.chaos.set_rule(rule)
    return {"status": "updated", "chaos": snapshot}


@router.post("/v1/ops/chaos/reset")
async def reset_chaos(request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    if not runtime.settings.app.enable_chaos_api:
        raise HTTPException(status_code=403, detail="Chaos API is disabled")
    snap = runtime.chaos.reset()
    for brk in runtime.breakers.values():
        brk.reset()
    runtime.cache.clear()
    return {"status": "reset", "chaos": snap}
