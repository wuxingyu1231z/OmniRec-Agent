"""SearchRecMixer: x-algorithm Home-Mixer inspired Fast Lane Orchestrator with 4-Level Fallback."""
from __future__ import annotations

import time
from typing import Any
from uuid import uuid4

from omnirec.engine.filters import apply_hard_filters
from omnirec.engine.recall import MultiChannelRecallEngine
from omnirec.engine.reranker import blend_organic_and_ads
from omnirec.engine.scorer import ONNXBatchScorer
from omnirec.feature_store.feature_extractor import OnlineFeatureExtractor
from omnirec.feature_store.online_store import OnlineFeatureStore, UserOnlineProfile
from omnirec.infra.cache import MultiLevelCache
from omnirec.infra.telemetry import (
    AD_ECPM_SUM,
    CIRCUIT_BREAKER_STATE,
    REQUEST_LATENCY_MS,
    REQUEST_TOTAL,
    STAGE_LATENCY_MS,
    STATE_TO_NUM,
    TRACE_ID_CTX,
)
from omnirec.schemas.models import (
    FallbackLevel,
    LaneType,
    RankedItem,
    ServeRequest,
    ServeResponse,
    StageLatency,
)
from omnirec.settings import Settings


class SearchRecMixer:
    """High-concurrency Fast Lane Engine: Cache -> Hydrate -> Parallel Recall -> Filter -> ONNX Score -> Ads/MMR -> L3 Fallback."""

    def __init__(
        self,
        settings: Settings,
        products_map: dict[str, dict[str, Any]],
        recall_engine: MultiChannelRecallEngine,
        scorer: ONNXBatchScorer,
        feature_store: OnlineFeatureStore,
        feature_extractor: OnlineFeatureExtractor,
        cache: MultiLevelCache,
        breakers: dict[str, Any],
    ) -> None:
        self.settings = settings
        self.products_map = products_map
        self.recall_engine = recall_engine
        self.scorer = scorer
        self.feature_store = feature_store
        self.feature_extractor = feature_extractor
        self.cache = cache
        self.breakers = breakers

    def _to_ranked_item(self, c: dict[str, Any]) -> RankedItem:
        p = c["product"]
        return RankedItem(
            product_id=str(c["product_id"]),
            title=str(p.get("title", "")),
            brand=str(p.get("brand", "generic")),
            category=str(p.get("category", "general")),
            color=str(p.get("color", "unknown")),
            price=float(p.get("price", 0.0)),
            rating=float(p.get("rating", 0.0)),
            review_count=int(p.get("review_count", 0)),
            is_ad=bool(c.get("is_ad_served", False)),
            recall_sources=list(c.get("recall_sources", [])),
            bm25_score=round(float(c.get("bm25_score", 0.0)), 4),
            dense_score=round(float(c.get("dense_score", 0.0)), 4),
            relevance_score=round(float(c.get("relevance_score", 0.0)), 4),
            pctr=round(float(c.get("pctr", 0.0)), 4),
            pcvr=round(float(c.get("pcvr", 0.0)), 4),
            ecpm=round(float(c.get("ecpm", 0.0)), 4),
            actual_cpc=round(float(c.get("actual_cpc", 0.0)), 4),
            final_score=round(float(c.get("final_score", 0.0)), 4),
            position=int(c.get("position", 0)),
        )

    def _build_l3_static_response(
        self,
        req: ServeRequest,
        trace_id: str,
        reasons: list[str],
        t_start: float,
        profile: UserOnlineProfile | None = None,
    ) -> ServeResponse:
        # An empty intersection is a legitimate result, not a dependency failure.
        empty = {"all_filtered_l3_backfill", "negative_cache_hit"}.intersection(reasons)
        pids = [] if empty else self.recall_engine.get_static_fallback_pids(req.filters.categories, top_k=50)
        candidates = [{"product_id": pid, "product": self.products_map[pid]}
                      for pid in pids if pid in self.products_map]
        safe = apply_hard_filters(candidates, req.filters, profile or self.feature_store.local_profile(req.user_id),
                                  self.feature_store, self.settings.ads.freq_cap_per_user)
        items: list[RankedItem] = []
        for cand in safe:
            pid, prod = cand["product_id"], cand["product"]
            items.append(
                RankedItem(
                    product_id=pid,
                    title=str(prod.get("title", "")),
                    brand=str(prod.get("brand", "generic")),
                    category=str(prod.get("category", "general")),
                    color=str(prod.get("color", "unknown")),
                    price=float(prod.get("price", 0.0)),
                    rating=float(prod.get("rating", 0.0)),
                    review_count=int(prod.get("review_count", 0)),
                    is_ad=False,
                    recall_sources=["static_l3_hot"],
                    relevance_score=0.5,
                    pctr=float(prod.get("item_hist_ctr", 0.05)),
                    pcvr=float(prod.get("item_hist_cvr", 0.02)),
                    final_score=0.5,
                    position=len(items) + 1,
                )
            )
            if len(items) >= req.top_k:
                break

        total_ms = (time.perf_counter() - t_start) * 1000.0
        return ServeResponse(
            trace_id=trace_id,
            lane=LaneType.FAST,
            fallback_level=FallbackLevel.L3_STATIC_FALLBACK,
            cache_hit="miss",
            degraded_reasons=reasons,
            items=items,
            total_candidates_recalled=len(items),
            ad_count=0,
            total_ecpm=0.0,
            latency=StageLatency(total_ms=round(total_ms, 3)),
        )

    def _update_breaker_metrics(self) -> None:
        for dep, brk in self.breakers.items():
            CIRCUIT_BREAKER_STATE.labels(dependency=dep).set(STATE_TO_NUM.get(brk.state.value, 0.0))

    async def _execute_pipeline(self, req: ServeRequest, trace_id: str) -> ServeResponse:
        t0 = time.perf_counter()
        degraded_reasons: list[str] = []
        fallback_level = FallbackLevel.L0_FULL

        # Stage 1: Query & User Hydration
        t_h = time.perf_counter()
        try:
            user_prof = await self.feature_store.get_user_profile(req.user_id)
        except Exception as exc:
            degraded_reasons.append(f"feature_store_failed:{type(exc).__name__}")
            # Do not use stale history for I2I after a hydration failure.
            local = self.feature_store.local_profile(req.user_id)
            user_prof = UserOnlineProfile(user_id=req.user_id, disliked_ids=local.disliked_ids,
                                          ad_impressions=local.ad_impressions)
            fallback_level = FallbackLevel.L2_LITE_RANK
        hydrate_ms = (time.perf_counter() - t_h) * 1000.0

        queries = [req.query] if req.query.strip() else []
        for rq in req.rewritten_queries:
            if rq.strip() and rq not in queries:
                queries.append(rq.strip())
        if not queries:
            # Pure personalized feed mode: derive query from top user affinity categories
            top_cats = sorted(user_prof.cat_affinity.items(), key=lambda x: x[1], reverse=True)
            queries = [top_cats[0][0]] if top_cats else ["wireless"]

        # Stage 2: Parallel 4-Channel Recall
        t_r = time.perf_counter()
        recalled, recall_degraded = await self.recall_engine.parallel_recall(
            queries=queries,
            recent_item_ids=user_prof.recent_item_ids,
            target_categories=req.filters.categories,
            top_k_per_channel=self.settings.ranking.recall_top_k_per_channel,
            enable_ads=req.enable_ads,
            timeout_ms=self.settings.sla.recall_timeout_ms,
        )
        recall_ms = (time.perf_counter() - t_r) * 1000.0
        if recall_degraded:
            degraded_reasons.extend(recall_degraded)
            if fallback_level == FallbackLevel.L0_FULL:
                fallback_level = FallbackLevel.L2_LITE_RANK

        # Guardrail: never serve pure-ad results when zero organic candidates were recalled
        has_organic = any(any(src != "ads" for src in c.sources) for c in recalled)
        if not recalled or not has_organic:
            if degraded_reasons:
                return self._build_l3_static_response(req, trace_id, degraded_reasons + ["empty_organic_recall_l3"], t0, user_prof)
            return self._build_l3_static_response(req, trace_id, ["zero_recall_static_backfill"], t0, user_prof)

        # Stage 3: Candidate Hydration & Hard Filter
        t_f = time.perf_counter()
        hydrated: list[dict[str, Any]] = []
        for rc in recalled[: self.settings.ranking.max_candidates_to_rank * 2]:
            prod = self.products_map.get(rc.product_id)
            if prod is None:
                continue
            hydrated.append(
                {
                    "product_id": rc.product_id,
                    "product": prod,
                    "recall_sources": list(rc.sources),
                    "bm25_score": rc.bm25_score,
                    "dense_score": rc.dense_score,
                    "i2i_score": rc.i2i_score,
                    "rrf_score": rc.rrf_score,
                }
            )

        filtered = apply_hard_filters(
            candidates=hydrated,
            filters=req.filters,
            user_profile=user_prof,
            feature_store=self.feature_store,
            freq_cap_per_user=self.settings.ads.freq_cap_per_user,
        )[: self.settings.ranking.max_candidates_to_rank]
        filter_ms = (time.perf_counter() - t_f) * 1000.0

        if not filtered:
            return self._build_l3_static_response(req, trace_id, degraded_reasons + ["all_filtered_l3_backfill"], t0, user_prof)

        # Stage 4: Unified FG Feature Extraction & ONNX Runtime Batch Scoring
        t_s = time.perf_counter()
        dense_x, cand_emb, hist_emb, hist_mask = self.feature_extractor.build_batch(
            query=queries[0],
            candidates=filtered,
            user_profile=user_prof.to_feature_dict(),
            embeddings=self.recall_engine.embeddings,
            pid_to_idx=self.recall_engine.pid_to_idx,
            budget_max=req.filters.max_price,
            agent_preferences=req.soft_preferences,
        )

        rel, pctr, pcvr, fused, used_lite, score_reason = await self.scorer.score_batch(
            dense_x=dense_x,
            cand_emb=cand_emb,
            hist_emb=hist_emb,
            hist_mask=hist_mask,
            timeout_ms=self.settings.sla.scorer_timeout_ms,
            query=queries[0],
            candidates=filtered,
        )
        score_ms = (time.perf_counter() - t_s) * 1000.0
        if used_lite:
            if score_reason:
                degraded_reasons.append(score_reason)
            fallback_level = FallbackLevel.L2_LITE_RANK

        for idx, cand in enumerate(filtered):
            cand["relevance_score"] = float(rel[idx])
            cand["pctr"] = float(pctr[idx])
            cand["pcvr"] = float(pcvr[idx])
            cand["final_score"] = float(fused[idx])

        # Stage 5: Commercial Ad eCPM Mixing + MMR Diversity Re-ranking
        t_rr = time.perf_counter()
        blended = blend_organic_and_ads(
            scored_candidates=filtered,
            embeddings=self.recall_engine.embeddings,
            pid_to_idx=self.recall_engine.pid_to_idx,
            top_k=req.top_k,
            enable_ads=req.enable_ads,
            enable_mmr=req.enable_mmr,
            max_ads_per_page=self.settings.ads.max_ads_per_page,
            min_ad_spacing=self.settings.ads.min_ad_spacing,
            min_ad_relevance=self.settings.ads.min_ad_relevance,
            ecpm_alpha=self.settings.ads.ecpm_alpha,
            mmr_lambda=self.settings.ranking.mmr_lambda,
            brand_window_size=self.settings.ranking.brand_window_size,
        )
        rerank_ms = (time.perf_counter() - t_rr) * 1000.0

        ranked_items = [self._to_ranked_item(c) for c in blended]
        ad_items = [(it.product_id, it.actual_cpc) for it in ranked_items if it.is_ad]
        total_ecpm = round(sum(it.ecpm for it in ranked_items if it.is_ad), 4)

        # Stage 6: Side-Effects (Ad pacing & telemetry)
        if ad_items:
            self.feature_store.record_ad_impression_batch(req.user_id, ad_items)
            AD_ECPM_SUM.inc(total_ecpm)

        total_ms = (time.perf_counter() - t0) * 1000.0
        STAGE_LATENCY_MS.labels(stage="hydrate").observe(hydrate_ms)
        STAGE_LATENCY_MS.labels(stage="recall").observe(recall_ms)
        STAGE_LATENCY_MS.labels(stage="filter").observe(filter_ms)
        STAGE_LATENCY_MS.labels(stage="score").observe(score_ms)
        STAGE_LATENCY_MS.labels(stage="rerank").observe(rerank_ms)

        return ServeResponse(
            trace_id=trace_id,
            lane=LaneType.FAST,
            fallback_level=fallback_level,
            cache_hit="miss",
            degraded_reasons=degraded_reasons,
            items=ranked_items,
            total_candidates_recalled=len(recalled),
            ad_count=len(ad_items),
            total_ecpm=total_ecpm,
            latency=StageLatency(
                hydrate_ms=round(hydrate_ms, 3),
                recall_ms=round(recall_ms, 3),
                filter_ms=round(filter_ms, 3),
                score_ms=round(score_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    async def serve(self, req: ServeRequest, endpoint: str = "/v1/recsys/serve") -> ServeResponse:
        trace_id = TRACE_ID_CTX.get()
        if trace_id == "-":
            trace_id = uuid4().hex[:16]
        t_entry = time.perf_counter()

        try:
            if req.use_cache:
                cache_key = self.cache.build_key(
                    "serve-v2",
                    {
                        "user_id": req.user_id,
                        "query": req.query.strip().lower(),
                        "rewritten": [q.strip().lower() for q in req.rewritten_queries],
                        "top_k": req.top_k,
                        "filters": req.filters.model_dump(),
                        "preferences": req.soft_preferences,
                        "enable_ads": req.enable_ads,
                        "enable_mmr": req.enable_mmr,
                    },
                )

                async def _compute() -> dict[str, Any]:
                    resp = await self._execute_pipeline(req, trace_id)
                    return resp.model_dump(mode="json")

                cached_dict, hit_kind = await self.cache.get_or_compute(
                    cache_key,
                    _compute,
                    is_empty_fn=lambda d: not d or not d.get("items"),
                )
                if cached_dict is None:
                    resp = self._build_l3_static_response(req, trace_id, ["negative_cache_hit"], t_entry)
                    resp.cache_hit = hit_kind
                else:
                    resp = ServeResponse.model_validate(cached_dict)
                    resp.trace_id = trace_id
                    resp.cache_hit = hit_kind
                    if hit_kind in {"l1", "l2", "singleflight"}:
                        resp.latency.total_ms = round((time.perf_counter() - t_entry) * 1000.0, 3)
            else:
                resp = await self._execute_pipeline(req, trace_id)
        except Exception as exc:
            # Ultimate safety net: NEVER return 5xx on search/rec serving
            resp = self._build_l3_static_response(req, trace_id, [f"unhandled_error:{type(exc).__name__}"], t_entry)

        self._update_breaker_metrics()
        REQUEST_TOTAL.labels(
            endpoint=endpoint,
            lane=resp.lane.value,
            fallback_level=resp.fallback_level.value,
            cache_hit=resp.cache_hit,
        ).inc()
        REQUEST_LATENCY_MS.labels(endpoint=endpoint, lane=resp.lane.value).observe(resp.latency.total_ms)
        return resp
