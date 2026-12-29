"""Tests for Fast-Lane Mixer, Commercial Ad eCPM/GSP Guardrails, MMR Diversity, and Real-Time Feedback."""
from __future__ import annotations

from pathlib import Path

import pytest

from omnirec.app_state import create_runtime
from omnirec.engine.reranker import compute_intra_list_diversity
from omnirec.schemas.models import FallbackLevel, FeedbackEvent, HardFilters, ServeRequest


@pytest.mark.asyncio
async def test_fast_lane_mixer_ads_and_mmr(test_data_dir: Path) -> None:
    runtime = create_runtime()
    await runtime.startup(data_dir=test_data_dir)
    assert runtime.mixer is not None and runtime.recall_engine is not None

    resp = await runtime.mixer.serve(
        ServeRequest(
            user_id="u_0001",
            query="wireless noise cancelling headphones",
            top_k=10,
            enable_ads=True,
            enable_mmr=True,
            use_cache=False,
        )
    )
    assert resp.fallback_level == FallbackLevel.L0_FULL
    assert len(resp.items) == 10
    assert resp.ad_count <= runtime.settings.ads.max_ads_per_page

    # Verify ad relevance guardrail and GSP pricing <= bid
    ad_positions = [it.position for it in resp.items if it.is_ad]
    if len(ad_positions) >= 2:
        assert (ad_positions[1] - ad_positions[0]) >= runtime.settings.ads.min_ad_spacing
    for it in resp.items:
        if it.is_ad:
            assert it.relevance_score >= runtime.settings.ads.min_ad_relevance
            assert it.ecpm > 0
            assert it.actual_cpc <= runtime.products_map[it.product_id]["ad_bid"] + 1e-4

    # Verify MMR maintains healthy diversity
    ild = compute_intra_list_diversity(
        [it.product_id for it in resp.items],
        runtime.recall_engine.embeddings,
        runtime.recall_engine.pid_to_idx,
    )
    assert ild > 0.05
    await runtime.shutdown()


@pytest.mark.asyncio
async def test_hard_filters_and_realtime_dislike_closure(test_data_dir: Path) -> None:
    runtime = create_runtime()
    await runtime.startup(data_dir=test_data_dir)
    assert runtime.mixer is not None

    resp1 = await runtime.mixer.serve(
        ServeRequest(
            user_id="u_0002",
            query="waterproof hiking backpack",
            top_k=6,
            filters=HardFilters(max_price=150.0, exclude_colors=["black"]),
            use_cache=False,
        )
    )
    assert len(resp1.items) > 0
    for it in resp1.items:
        assert it.price <= 150.0
        assert it.color.lower() != "black"

    # Dislike the top item -> must immediately disappear from next request!
    disliked_pid = resp1.items[0].product_id
    await runtime.feature_store.record_feedback(
        FeedbackEvent(user_id="u_0002", product_id=disliked_pid, event_type="dislike"),
        runtime.products_map.get(disliked_pid),
    )
    resp2 = await runtime.mixer.serve(
        ServeRequest(
            user_id="u_0002",
            query="waterproof hiking backpack",
            top_k=6,
            filters=HardFilters(max_price=150.0, exclude_colors=["black"]),
            use_cache=False,
        )
    )
    assert disliked_pid not in [it.product_id for it in resp2.items]
    await runtime.shutdown()
