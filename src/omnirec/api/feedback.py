from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request

from omnirec.schemas.models import FeedbackEvent

router = APIRouter(prefix="/v1/events", tags=["Real-Time Feedback Closure"])


@router.post("/feedback")
async def record_feedback(event: FeedbackEvent, request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    prod = runtime.products_map.get(event.product_id)
    prof = await runtime.feature_store.record_feedback(event, prod)
    # Invalidate L1 cache on strong preference change so next feed reflects feedback immediately
    if event.event_type in {"add_to_cart", "purchase", "dislike"}:
        runtime.cache.clear()
    return {
        "status": "ok",
        "user_id": prof.user_id,
        "recent_item_ids": prof.recent_item_ids[:5],
        "cat_affinity": prof.cat_affinity,
        "avg_price": prof.avg_price,
    }


@router.get("/profile/{user_id}")
async def get_user_profile(user_id: str, request: Request) -> dict[str, Any]:
    runtime = request.app.state.runtime
    prof = await runtime.feature_store.get_user_profile(user_id)
    return prof.to_feature_dict()
