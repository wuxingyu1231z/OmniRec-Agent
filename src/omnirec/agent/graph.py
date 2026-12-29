"""LangGraph Slow Lane CommerceRecAgent with checkpointing, timeout degradation, and preference sync."""
from __future__ import annotations

import json
import re
import time
from typing import Any, AsyncIterator, TypedDict
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from omnirec.agent.grounding import build_grounded_fallback_reply, verify_grounded_reply
from omnirec.agent.reliability import RequestReliabilityGuard, merge_filters, normalize_and_repair_filters
from omnirec.agent.router import route_intent
from omnirec.engine.mixer import SearchRecMixer
from omnirec.feature_store.online_store import OnlineFeatureStore
from omnirec.infra.chaos import ChaosController
from omnirec.infra.circuit_breaker import CircuitBreaker
from omnirec.infra.telemetry import REQUEST_LATENCY_MS, REQUEST_TOTAL, STAGE_LATENCY_MS, TRACE_ID_CTX
from omnirec.schemas.models import (
    AgentShopRequest,
    AgentShopResponse,
    ExtractedSlots,
    FallbackLevel,
    HardFilters,
    LaneType,
    RankedItem,
    ServeRequest,
    StageLatency,
)
from omnirec.settings import Settings

KNOWN_COLORS = {"black", "blue", "green", "gray", "grey", "white", "red", "silver", "navy", "olive"}
KNOWN_CATEGORIES = {
    "audio": ("headphone", "earbud", "speaker", "microphone", "bluetooth", "anc", "audio"),
    "outdoor": ("backpack", "tent", "hiking", "camping", "jacket", "sleeping bag", "outdoor"),
    "electronics": ("keyboard", "mouse", "charger", "ssd", "laptop", "usb", "monitor", "electronics"),
    "home": ("purifier", "coffee", "vacuum", "lamp", "home", "hepa"),
    "fitness": ("yoga", "dumbbell", "water bottle", "smartwatch", "running", "fitness"),
    "kitchen": ("skillet", "kettle", "knife", "mug", "kitchen"),
}
SOFT_PREF_KEYWORDS = [
    "waterproof", "ultralight", "lightweight", "durable", "quiet", "whisper quiet",
    "ergonomic", "foldable", "compact", "travel", "2-day", "fast charge", "hi-res",
    "non-slip", "dishwasher safe", "leakproof", "wireless", "noise cancelling", "anc",
]


class ShoppingGraphState(TypedDict, total=False):
    user_id: str
    session_id: str
    request_id: str
    trace_id: str
    message: str
    top_k: int
    enable_ads: bool
    prior_slots: dict[str, Any] | None
    slots: dict[str, Any]
    items: list[dict[str, Any]]
    reply: str
    fallback_level: str
    degraded_reasons: list[str]
    grounded_sku_verified: bool
    grounded_sku_ids: list[str]
    rejected_hallucinated_ids: list[str]
    token_usage: dict[str, int]
    fast_latency: dict[str, float]
    agent_ms: float


def rule_extract_slots(message: str, known_brands: set[str], prior_slots: ExtractedSlots | None = None) -> ExtractedSlots:
    """Zero-cost deterministic slot & constraint extractor used both in rule mode and L1 LLM fallback."""
    lower = message.lower()

    # Price bounds
    max_price: float | None = None
    min_price: float | None = None
    m_between = re.search(r"between\s*\$?(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*\$?(\d+(?:\.\d+)?)", lower)
    if m_between:
        min_price = float(m_between.group(1))
        max_price = float(m_between.group(2))
    else:
        m_max = re.search(r"(?:under|below|less than|max|budget(?:\s*of)?|up to)\s*\$?(\d+(?:\.\d+)?)", lower)
        if m_max:
            max_price = float(m_max.group(1))
        m_min = re.search(r"(?:over|above|at least|min)\s*\$?(\d+(?:\.\d+)?)", lower)
        if m_min:
            min_price = float(m_min.group(1))

    # Rating constraint
    min_rating: float | None = None
    m_rat = re.search(r"(?:rating\s*(?:above|over|>=?)\s*|at least\s*)([34](?:\.\d)?)\s*(?:stars?)?", lower)
    if m_rat:
        min_rating = float(m_rat.group(1))

    # Exclusions:
    # 1) Unambiguous negative prepositions ("without screen protector", "exclude leather", "avoid plastic")
    # 2) Explicit "not <color/brand>" (avoids false positives on positive English product names like "no show socks" or "no slip mat")
    exclude_colors: list[str] = []
    exclude_brands: list[str] = []
    exclude_keywords: list[str] = []
    neg_spans: list[str] = []
    for m_exc in re.finditer(
        r"\b(?:without|exclude|avoid)\s+([a-z0-9\-]+(?:\s+[a-z0-9\-]+)?)(?=\s*(?:,|and|for|under|below|over|with|$))",
        lower,
    ):
        phrase = m_exc.group(1).strip()
        neg_spans.append(m_exc.group(0))
        words_p = phrase.split()
        first = words_p[0] if words_p else ""
        if len(words_p) == 1 and first in KNOWN_COLORS:
            exclude_colors.append("gray" if first == "grey" else first)
        elif len(words_p) == 1 and first in known_brands:
            exclude_brands.append(first)
        elif len(phrase) >= 3 and first not in {"too", "very", "any", "the", "a", "an", "expensive", "heavy", "cheap"}:
            exclude_keywords.append(phrase)

    for m_not in re.finditer(r"\bnot\s+([a-z0-9\-]+)", lower):
        tok = m_not.group(1).strip()
        if tok in KNOWN_COLORS:
            neg_spans.append(m_not.group(0))
            exclude_colors.append("gray" if tok == "grey" else tok)
        elif tok in known_brands:
            neg_spans.append(m_not.group(0))
            exclude_brands.append(tok)

    # Positive color & brand preferences
    preferred_colors: list[str] = []
    for c in KNOWN_COLORS:
        norm_c = "gray" if c == "grey" else c
        if re.search(rf"\b{c}\b", lower) and norm_c not in exclude_colors:
            preferred_colors.append(norm_c)

    include_brands: list[str] = []
    for b in known_brands:
        if len(b) >= 3 and re.search(rf"\b{re.escape(b)}\b", lower) and b not in exclude_brands:
            include_brands.append(b)

    # Category inference
    categories: list[str] = []
    for cat, kws in KNOWN_CATEGORIES.items():
        if any(kw in lower for kw in kws):
            categories.append(cat)

    # Soft preferences
    soft_prefs = [kw for kw in SOFT_PREF_KEYWORDS if kw in lower]

    # Scenario detection
    scenario = ""
    m_scen = re.search(r"\bfor\s+([a-z0-9\-\s]{3,30}?)(?:,|\.|under|not|without|$)", lower)
    if m_scen:
        scenario = m_scen.group(1).strip()

    # Clean core search query: remove ONLY negative clauses & price clauses while preserving positive intent
    core = lower
    for span in neg_spans:
        core = core.replace(span, " ")
    core = re.sub(r"\b(?:under|below|less than|over|above|between)\s*\$?\d+(?:\s*(?:and|to|-)\s*\$?\d+)?", " ", core)
    core = re.sub(r"\b(?:i need|i want|looking for|please|recommend|suggest|suitable for|make it)\b", " ", core)
    core = re.sub(r"[^a-z0-9\s\-]", " ", core)
    core = re.sub(r"\s+", " ", core).strip()

    if not core and prior_slots and prior_slots.core_query:
        core = prior_slots.core_query

    needs_clarification = (not core or len(core) < 3) and not categories and (prior_slots is None or not prior_slots.core_query)
    clarification_q = (
        "Could you share what type of product you are looking for and your approximate budget (e.g., wireless headphones under $100)?"
        if needs_clarification
        else ""
    )

    rewrites: list[str] = []
    raw_clean = re.sub(r"\s+", " ", message.strip().lower())
    if neg_spans:
        # When explicit exclusions exist, prioritize positive core_query so dense/BM25 don't match excluded items
        if core:
            rewrites.append(core)
        if soft_prefs and core:
            rewrites.append(f"{core} {' '.join(soft_prefs[:2])}".strip())
    else:
        # Preserve rich original semantics for pretrained BGE bi-encoder + add concise stripped query for BM25
        if raw_clean:
            rewrites.append(raw_clean)
        if core and core != raw_clean:
            rewrites.append(core)
    rewrites = list(dict.fromkeys(rewrites))[:3]
    primary_query = rewrites[0] if rewrites else (core or raw_clean)

    cur_filters = normalize_and_repair_filters(
        HardFilters(
            min_price=min_price,
            max_price=max_price,
            categories=categories,
            include_brands=include_brands,
            exclude_brands=exclude_brands,
            exclude_keywords=exclude_keywords,
            exclude_colors=exclude_colors,
            preferred_colors=preferred_colors,
            min_rating=min_rating,
            in_stock_only=True,
        )
    )
    merged_filters = merge_filters(prior_slots.filters if prior_slots else None, cur_filters)

    merged_soft = list(dict.fromkeys((prior_slots.soft_preferences if prior_slots else []) + soft_prefs))
    return ExtractedSlots(
        core_query=primary_query or (categories[0] if categories else message.strip()),
        rewritten_queries=rewrites,
        filters=merged_filters,
        usage_scenario=scenario or (prior_slots.usage_scenario if prior_slots else ""),
        soft_preferences=merged_soft,
        needs_clarification=needs_clarification,
        clarification_question=clarification_q,
    )


class CommerceRecAgent:
    """LangGraph Slow Lane Shopping Agent integrated with Fast Lane SearchRecMixer."""

    def __init__(
        self,
        settings: Settings,
        mixer: SearchRecMixer,
        feature_store: OnlineFeatureStore,
        llm_breaker: CircuitBreaker,
        chaos: ChaosController,
        known_brands: set[str],
    ) -> None:
        self.settings = settings
        self.mixer = mixer
        self.feature_store = feature_store
        self.llm_breaker = llm_breaker
        self.chaos = chaos
        self.known_brands = {b.lower() for b in known_brands if b}

        # Session state & request idempotency ledger
        self._session_slots: dict[str, ExtractedSlots] = {}
        self._idempotency_cache: dict[str, AgentShopResponse] = {}
        self._checkpointer = MemorySaver()
        self._graph = self._compile_graph()

    async def _llm_extract_slots(self, message: str, prior_slots: ExtractedSlots | None) -> tuple[ExtractedSlots, dict[str, int]]:
        async def _call_llm() -> tuple[ExtractedSlots, dict[str, int]]:
            await self.chaos.maybe_inject("llm")
            if self.settings.agent.llm_mode == "openai" and self.settings.agent.llm_api_key:
                from langchain_openai import ChatOpenAI

                llm = ChatOpenAI(
                    model=self.settings.agent.llm_model,
                    api_key=self.settings.agent.llm_api_key,
                    base_url=self.settings.agent.llm_base_url,
                    temperature=0.0,
                    timeout=self.settings.sla.agent_step_timeout_ms / 1000.0,
                )
                prompt = (
                    "Extract e-commerce search slots as strict JSON with keys: "
                    "core_query, rewritten_queries (list), usage_scenario, soft_preferences (list), "
                    "needs_clarification (bool), clarification_question, "
                    "filters: {min_price, max_price, categories, include_brands, exclude_brands, exclude_keywords, exclude_colors, preferred_colors, min_rating}.\n"
                    f"Prior slots: {prior_slots.model_dump_json() if prior_slots else '{}'}\n"
                    f"User message: {message}"
                )
                resp = await llm.ainvoke(prompt)
                content = str(resp.content).strip()
                m = re.search(r"\{.*\}", content, re.S)
                parsed = json.loads(m.group(0) if m else content)
                raw_filters = normalize_and_repair_filters(parsed.get("filters") or {})
                merged = merge_filters(prior_slots.filters if prior_slots else None, raw_filters)
                slots = ExtractedSlots(
                    core_query=str(parsed.get("core_query") or message),
                    rewritten_queries=list(parsed.get("rewritten_queries") or [])[: self.settings.agent.max_query_rewrites],
                    filters=merged,
                    usage_scenario=str(parsed.get("usage_scenario") or ""),
                    soft_preferences=list(parsed.get("soft_preferences") or []),
                    needs_clarification=bool(parsed.get("needs_clarification", False)),
                    clarification_question=str(parsed.get("clarification_question") or ""),
                )
                meta = getattr(resp, "usage_metadata", None) or {}
                usage = {
                    "prompt_tokens": int(meta.get("input_tokens", 120)),
                    "completion_tokens": int(meta.get("output_tokens", 80)),
                }
                return slots, usage

            # Deterministic rule mode (zero-cost CI / load test / offline demo)
            slots = rule_extract_slots(message, self.known_brands, prior_slots)
            usage = {"prompt_tokens": max(32, len(message.split()) * 4), "completion_tokens": 48}
            return slots, usage

        return await self.llm_breaker.call(_call_llm, timeout_ms=self.settings.sla.agent_step_timeout_ms)

    async def _llm_synthesize_reply(self, query: str, slots: ExtractedSlots, items: list[RankedItem]) -> tuple[str, dict[str, int]]:
        async def _call_llm() -> tuple[str, dict[str, int]]:
            await self.chaos.maybe_inject("llm")
            if self.settings.agent.llm_mode == "openai" and self.settings.agent.llm_api_key:
                from langchain_openai import ChatOpenAI

                llm = ChatOpenAI(
                    model=self.settings.agent.llm_model,
                    api_key=self.settings.agent.llm_api_key,
                    base_url=self.settings.agent.llm_base_url,
                    temperature=0.2,
                    timeout=self.settings.sla.agent_step_timeout_ms / 1000.0,
                )
                catalog_ctx = [
                    {
                        "product_id": it.product_id,
                        "title": it.title,
                        "brand": it.brand,
                        "color": it.color,
                        "price": it.price,
                        "rating": it.rating,
                        "is_ad": it.is_ad,
                    }
                    for it in items[:5]
                ]
                prompt = (
                    "You are an e-commerce shopping advisor. Recommend from ONLY these verified catalog items "
                    "and cite exact [product_id] tags. Never invent any SKU or price.\n"
                    f"User constraints: {slots.model_dump_json()}\n"
                    f"Verified candidates: {json.dumps(catalog_ctx, ensure_ascii=False)}"
                )
                resp = await llm.ainvoke(prompt)
                meta = getattr(resp, "usage_metadata", None) or {}
                usage = {
                    "prompt_tokens": int(meta.get("input_tokens", 200)),
                    "completion_tokens": int(meta.get("output_tokens", 120)),
                }
                return str(resp.content), usage

            reply = build_grounded_fallback_reply(query, items, degraded=False)
            return reply, {"prompt_tokens": 64, "completion_tokens": 96}

        return await self.llm_breaker.call(_call_llm, timeout_ms=self.settings.sla.agent_step_timeout_ms)

    def _compile_graph(self):
        graph = StateGraph(ShoppingGraphState)

        async def parse_intent_node(state: ShoppingGraphState) -> ShoppingGraphState:
            t0 = time.perf_counter()
            prior = ExtractedSlots.model_validate(state["prior_slots"]) if state.get("prior_slots") else None
            reasons = list(state.get("degraded_reasons") or [])
            fallback = state.get("fallback_level") or FallbackLevel.L0_FULL.value
            usage = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0})

            try:
                slots, step_usage = await self._llm_extract_slots(state["message"], prior)
                usage["prompt_tokens"] += step_usage["prompt_tokens"]
                usage["completion_tokens"] += step_usage["completion_tokens"]
            except Exception as exc:
                reasons.append(f"llm_intent_fallback:{type(exc).__name__}")
                fallback = FallbackLevel.L1_NO_AGENT.value
                slots = rule_extract_slots(state["message"], self.known_brands, prior)

            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                "slots": slots.model_dump(mode="json"),
                "degraded_reasons": reasons,
                "fallback_level": fallback,
                "token_usage": usage,
                "agent_ms": float(state.get("agent_ms", 0.0)) + elapsed,
            }

        async def retrieve_fast_lane_node(state: ShoppingGraphState) -> ShoppingGraphState:
            slots = ExtractedSlots.model_validate(state["slots"])
            if slots.needs_clarification:
                return {"items": [], "fast_latency": {}}

            serve_req = ServeRequest(
                user_id=state["user_id"],
                query=slots.core_query,
                rewritten_queries=slots.rewritten_queries,
                top_k=state["top_k"],
                filters=slots.filters,
                soft_preferences={
                    "preferred_brands": slots.filters.include_brands,
                    "preferred_colors": slots.filters.preferred_colors,
                    "soft_preferences": slots.soft_preferences,
                },
                enable_ads=state["enable_ads"],
                enable_mmr=True,
                use_cache=True,
            )
            resp = await self.mixer.serve(serve_req, endpoint="/v1/agent/shop:fast_call")

            reasons = list(state.get("degraded_reasons") or []) + list(resp.degraded_reasons)
            cur_fb = FallbackLevel(state.get("fallback_level") or FallbackLevel.L0_FULL.value)
            order = [
                FallbackLevel.L0_FULL,
                FallbackLevel.L1_NO_AGENT,
                FallbackLevel.L2_LITE_RANK,
                FallbackLevel.L3_STATIC_FALLBACK,
            ]
            worst_fb = max([cur_fb, resp.fallback_level], key=lambda x: order.index(x))

            return {
                "items": [it.model_dump(mode="json") for it in resp.items],
                "degraded_reasons": reasons,
                "fallback_level": worst_fb.value,
                "fast_latency": resp.latency.model_dump(),
            }

        async def synthesize_and_ground_node(state: ShoppingGraphState) -> ShoppingGraphState:
            t0 = time.perf_counter()
            slots = ExtractedSlots.model_validate(state["slots"])
            items = [RankedItem.model_validate(d) for d in (state.get("items") or [])]
            reasons = list(state.get("degraded_reasons") or [])
            fallback = state.get("fallback_level") or FallbackLevel.L0_FULL.value
            usage = dict(state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0})

            if slots.needs_clarification:
                return {
                    "reply": slots.clarification_question,
                    "grounded_sku_verified": True,
                    "grounded_sku_ids": [],
                    "rejected_hallucinated_ids": [],
                    "agent_ms": float(state.get("agent_ms", 0.0)) + (time.perf_counter() - t0) * 1000.0,
                }

            if fallback != FallbackLevel.L0_FULL.value:
                raw_reply = build_grounded_fallback_reply(slots.core_query, items, degraded=True)
            else:
                try:
                    raw_reply, step_usage = await self._llm_synthesize_reply(slots.core_query, slots, items)
                    usage["prompt_tokens"] += step_usage["prompt_tokens"]
                    usage["completion_tokens"] += step_usage["completion_tokens"]
                except Exception as exc:
                    reasons.append(f"llm_synth_fallback:{type(exc).__name__}")
                    fallback = FallbackLevel.L1_NO_AGENT.value
                    raw_reply = build_grounded_fallback_reply(slots.core_query, items, degraded=True)

            grounding = verify_grounded_reply(raw_reply, items, slots.core_query)

            # Sync structured preferences back to Online Feature Store (closed loop!)
            await self.feature_store.upsert_agent_preferences(
                state["user_id"],
                {
                    "preferred_brands": slots.filters.include_brands,
                    "preferred_colors": slots.filters.preferred_colors,
                    "soft_preferences": slots.soft_preferences,
                    "last_budget_max": slots.filters.max_price,
                },
            )

            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                "reply": grounding.safe_reply,
                "grounded_sku_verified": grounding.verified,
                "grounded_sku_ids": grounding.grounded_sku_ids,
                "rejected_hallucinated_ids": grounding.rejected_hallucinated_ids,
                "degraded_reasons": reasons,
                "fallback_level": fallback,
                "token_usage": usage,
                "agent_ms": float(state.get("agent_ms", 0.0)) + elapsed,
            }

        graph.add_node("parse_intent", parse_intent_node)
        graph.add_node("retrieve_fast_lane", retrieve_fast_lane_node)
        graph.add_node("synthesize_and_ground", synthesize_and_ground_node)
        graph.set_entry_point("parse_intent")
        graph.add_edge("parse_intent", "retrieve_fast_lane")
        graph.add_edge("retrieve_fast_lane", "synthesize_and_ground")
        graph.add_edge("synthesize_and_ground", END)
        return graph.compile(checkpointer=self._checkpointer)

    async def shop(self, req: AgentShopRequest) -> AgentShopResponse:
        trace_id = TRACE_ID_CTX.get()
        if trace_id == "-":
            trace_id = uuid4().hex[:16]
        request_id = req.request_id or uuid4().hex[:16]

        # Idempotent replay by request_id (ported from AgentChat RunService)
        idem_key = f"{req.user_id}:{request_id}"
        if req.request_id and idem_key in self._idempotency_cache:
            cached_resp = self._idempotency_cache[idem_key].model_copy(deep=True)
            cached_resp.trace_id = trace_id
            return cached_resp

        t0 = time.perf_counter()
        prior_slots = self._session_slots.get(req.session_id)
        decision = route_intent(req.message, has_prior_session=prior_slots is not None, force_lane=req.force_lane)

        # Fast-lane short-circuit for simple head queries (saves LLM latency & tokens!)
        if decision.lane == LaneType.FAST:
            serve_resp = await self.mixer.serve(
                ServeRequest(
                    user_id=req.user_id,
                    query=req.message,
                    top_k=req.top_k,
                    enable_ads=req.enable_ads,
                    enable_mmr=True,
                ),
                endpoint="/v1/agent/shop:fast_direct",
            )
            slots = ExtractedSlots(core_query=req.message.strip(), rewritten_queries=[req.message.strip()])
            reply = build_grounded_fallback_reply(req.message, serve_resp.items, degraded=False)
            total_ms = (time.perf_counter() - t0) * 1000.0
            serve_resp.latency.total_ms = round(total_ms, 3)
            resp = AgentShopResponse(
                trace_id=trace_id,
                session_id=req.session_id,
                request_id=request_id,
                lane=LaneType.FAST,
                fallback_level=serve_resp.fallback_level,
                degraded_reasons=serve_resp.degraded_reasons,
                slots=slots,
                items=serve_resp.items,
                reply=reply,
                grounded_sku_verified=True,
                grounded_sku_ids=[it.product_id for it in serve_resp.items[:5]],
                rejected_hallucinated_ids=[],
                latency=serve_resp.latency,
                token_usage={"prompt_tokens": 0, "completion_tokens": 0},
            )
            if req.request_id:
                self._idempotency_cache[idem_key] = resp
            return resp

        # Slow Lane LangGraph execution with SLA guard
        guard = RequestReliabilityGuard(
            request_id=request_id,
            max_tool_calls=self.settings.agent.max_tool_calls,
            total_budget_ms=self.settings.sla.agent_total_timeout_ms,
        )
        initial_state: ShoppingGraphState = {
            "user_id": req.user_id,
            "session_id": req.session_id,
            "request_id": request_id,
            "trace_id": trace_id,
            "message": req.message,
            "top_k": req.top_k,
            "enable_ads": req.enable_ads,
            "prior_slots": prior_slots.model_dump(mode="json") if prior_slots else None,
            "degraded_reasons": [],
            "fallback_level": FallbackLevel.L0_FULL.value,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0},
            "agent_ms": 0.0,
        }
        config = {"configurable": {"thread_id": req.session_id}}
        final_state = await self._graph.ainvoke(initial_state, config=config)

        slots = ExtractedSlots.model_validate(final_state["slots"])
        self._session_slots[req.session_id] = slots
        items = [RankedItem.model_validate(d) for d in (final_state.get("items") or [])]
        fast_lat = final_state.get("fast_latency") or {}
        total_ms = guard.elapsed_ms

        lat = StageLatency(
            hydrate_ms=round(float(fast_lat.get("hydrate_ms", 0.0)), 3),
            recall_ms=round(float(fast_lat.get("recall_ms", 0.0)), 3),
            filter_ms=round(float(fast_lat.get("filter_ms", 0.0)), 3),
            score_ms=round(float(fast_lat.get("score_ms", 0.0)), 3),
            rerank_ms=round(float(fast_lat.get("rerank_ms", 0.0)), 3),
            agent_ms=round(float(final_state.get("agent_ms", 0.0)), 3),
            total_ms=round(total_ms, 3),
        )
        fb_level = FallbackLevel(final_state.get("fallback_level") or FallbackLevel.L0_FULL.value)

        STAGE_LATENCY_MS.labels(stage="agent").observe(lat.agent_ms)
        REQUEST_TOTAL.labels(
            endpoint="/v1/agent/shop",
            lane=LaneType.SLOW_AGENT.value,
            fallback_level=fb_level.value,
            cache_hit="miss",
        ).inc()
        REQUEST_LATENCY_MS.labels(endpoint="/v1/agent/shop", lane=LaneType.SLOW_AGENT.value).observe(lat.total_ms)

        resp = AgentShopResponse(
            trace_id=trace_id,
            session_id=req.session_id,
            request_id=request_id,
            lane=LaneType.SLOW_AGENT,
            fallback_level=fb_level,
            degraded_reasons=list(final_state.get("degraded_reasons") or []),
            slots=slots,
            items=items,
            reply=str(final_state.get("reply") or ""),
            grounded_sku_verified=bool(final_state.get("grounded_sku_verified", True)),
            grounded_sku_ids=list(final_state.get("grounded_sku_ids") or []),
            rejected_hallucinated_ids=list(final_state.get("rejected_hallucinated_ids") or []),
            latency=lat,
            token_usage=dict(final_state.get("token_usage") or {"prompt_tokens": 0, "completion_tokens": 0}),
        )
        if req.request_id:
            self._idempotency_cache[idem_key] = resp
        return resp

    async def stream_shop(self, req: AgentShopRequest) -> AsyncIterator[str]:
        """SSE streaming endpoint: emits lane decision -> item cards early -> reply chunks -> done."""
        resp = await self.shop(req)
        yield f"event: lane_decision\ndata: {json.dumps({'lane': resp.lane.value, 'fallback_level': resp.fallback_level.value, 'slots': resp.slots.model_dump()}, ensure_ascii=False)}\n\n"
        yield f"event: items_card\ndata: {json.dumps([it.model_dump() for it in resp.items], ensure_ascii=False)}\n\n"
        for line in resp.reply.splitlines():
            yield f"event: token_chunk\ndata: {json.dumps({'text': line + chr(10)}, ensure_ascii=False)}\n\n"
        yield f"event: done\ndata: {json.dumps(resp.model_dump(mode='json'), ensure_ascii=False)}\n\n"
