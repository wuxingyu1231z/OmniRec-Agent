"""Tests for Intent Router, Grounded SKU Guardrail, Multi-Turn Agent, Idempotency, and FastAPI Endpoints."""
from __future__ import annotations

from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from omnirec.agent.grounding import verify_grounded_reply
from omnirec.agent.reliability import normalize_and_repair_filters
from omnirec.agent.router import route_intent
from omnirec.main import create_app
from omnirec.schemas.models import LaneType, RankedItem


def test_intent_complexity_router() -> None:
    head = route_intent("wireless headphones")
    assert head.lane == LaneType.FAST

    complex_q = route_intent("I need a waterproof hiking backpack under $100, not black, for 2-day trip")
    assert complex_q.lane == LaneType.SLOW_AGENT
    assert complex_q.complexity_score >= 0.45


def test_filter_self_healing() -> None:
    repaired = normalize_and_repair_filters(
        {"min_price": "200", "max_price": "80", "min_rating": "6.5", "exclude_colors": "Black, null, red"}
    )
    assert repaired.min_price == 80.0
    assert repaired.max_price == 200.0
    assert repaired.min_rating == 5.0
    assert repaired.exclude_colors == ["black", "red"]


def test_grounded_sku_guardrail_blocks_hallucination() -> None:
    real_items = [
        RankedItem(
            product_id="SKU000010",
            title="Osprey Waterproof Backpack",
            brand="Osprey",
            category="outdoor",
            color="blue",
            price=89.99,
            rating=4.7,
            review_count=412,
        )
    ]
    hallucinated_text = "I strongly recommend [SKU999999] Fake Ultra Pack and [SKU000010]."
    res = verify_grounded_reply(hallucinated_text, real_items, "hiking backpack")
    assert res.verified is True
    assert "SKU999999" in res.rejected_hallucinated_ids
    assert "SKU999999" not in res.safe_reply
    assert "SKU000010" in res.safe_reply


@pytest.mark.asyncio
async def test_fastapi_end_to_end_and_idempotency(test_data_dir: Path) -> None:
    app = create_app(data_dir=test_data_dir)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            r_ready = await client.get("/ready")
            assert r_ready.status_code == 200
            assert r_ready.json()["status"] == "ready"

            # Fast lane serve
            r_serve = await client.post("/v1/recsys/serve", json={"user_id": "u_0001", "query": "wireless headphones", "top_k": 5})
            assert r_serve.status_code == 200
            assert len(r_serve.json()["items"]) == 5

            # Slow lane agent + request_id idempotency
            payload = {
                "user_id": "u_0001",
                "session_id": "e2e-sess-1",
                "request_id": "idem-001",
                "message": "I need a waterproof hiking backpack under $140 not black",
                "top_k": 5,
            }
            r_a1 = await client.post("/v1/agent/shop", json=payload)
            r_a2 = await client.post("/v1/agent/shop", json=payload)
            assert r_a1.status_code == 200 and r_a2.status_code == 200
            assert r_a1.json()["request_id"] == r_a2.json()["request_id"] == "idem-001"
            assert r_a1.json()["lane"] == "slow_agent"
            assert r_a1.json()["grounded_sku_verified"] is True

            # Streaming SSE endpoint
            r_sse = await client.post("/v1/agent/shop/stream", json=payload)
            assert r_sse.status_code == 200
            assert "event: items_card" in r_sse.text
            assert "event: done" in r_sse.text

            # Prometheus metrics
            r_met = await client.get("/metrics")
            assert r_met.status_code == 200
            assert "omnirec_requests_total" in r_met.text
