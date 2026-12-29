"""LangGraph Slow Lane CommerceRecAgent with bounded session state, timeout degradation, and preference sync."""
from __future__ import annotations

import asyncio
import json
import re
import time
from typing import Any, AsyncIterator, TypedDict
from uuid import uuid4

from cachetools import TTLCache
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
    reply_regenerated: bool
    grounded_sku_verified: bool
    grounded_sku_ids: list[str]
    rejected_hallucinated_ids: list[str]
    token_usage: dict[str, int]
    fast_latency: dict[str, float]
    agent_ms: float


BETWEEN = re.compile(r"\bbetween\s*\$?(\d+(?:\.\d+)?)\s*(?:and|to|-)\s*\$?(\d+(?:\.\d+)?)")
MAX_PRICE = re.compile(r"\b(?:under|below|less than|cheaper than|max(?:imum)?|budget(?:\s+of)?|up to)\s*\$?(\d+(?:\.\d+)?)")
MIN_PRICE = re.compile(r"\b(?:over|above|at least|min(?:imum)?)\s*\$?(\d+(?:\.\d+)?)")
RATING = re.compile(r"\b(?:rating\s*(?:above|over|>=?)?\s*([0-5](?:\.\d+)?)|(?:at least\s*)?([0-5](?:\.\d+)?)\s*stars?)\b")
ALLOW_COLOR = re.compile(r"\b(?:allow\s+([a-z]+)|([a-z]+)\s+(?:is\s+)?(?:ok|okay|fine|allowed)(?:\s+now)?)\b")
FILLER = re.compile(r"\b(?:i need|i want|looking for|please|recommend|suggest|suitable for|make it|"
                    r"also|keep it|keep|make sure it is|if possible|prefer|instead|actually|now|budget|and)\b")


def rule_extract_slots(message: str, known_brands: set[str], prior_slots: ExtractedSlots | None = None) -> ExtractedSlots:
    """Extract constraints independently of routing. A modifier-only turn retains the subject."""
    lower = message.lower().strip()
    filters = HardFilters()
    clear_budget = bool(re.search(r"\b(?:no budget(?: limit)?|remove (?:the )?(?:price limit|budget))\b", lower))
    text = re.sub(r"\b(?:no budget(?: limit)?|remove (?:the )?(?:price limit|budget))\b", " ", lower)
    if rating := RATING.search(text):
        filters.min_rating = min(5.0, float(rating[1] or rating[2]))
        text = RATING.sub(" ", text)
    if bounds := BETWEEN.search(text):
        filters.min_price, filters.max_price = sorted((float(bounds[1]), float(bounds[2])))
        text = BETWEEN.sub(" ", text)
    if upper := MAX_PRICE.search(text):
        filters.max_price = float(upper[1])
        text = MAX_PRICE.sub(" ", text)
    if minimum := MIN_PRICE.search(text):
        filters.min_price = float(minimum[1])
        text = MIN_PRICE.sub(" ", text)

    allowed = {m[1] or m[2] for m in ALLOW_COLOR.finditer(text)}
    text = ALLOW_COLOR.sub(" ", text)
    for m in re.finditer(r"\b(?:not|no|without|exclude|avoid)\s+([\w-]+)", text):
        word = m[1]
        if word in KNOWN_COLORS:
            filters.exclude_colors.append(word.replace("grey", "gray"))
        elif word in known_brands:
            filters.exclude_brands.append(word)
        else:
            continue
        text = text.replace(m[0], " ")
    for m in re.finditer(r"\b(?:without|exclude|avoid)\s+([\w-]+(?:\s+[\w-]+)??)(?=\s*(?:,|and\b|for\b|with\b|$))", text):
        filters.exclude_keywords.append(m[1])
        text = text.replace(m[0], " ")

    core = " ".join(re.sub(r"[^\w\s-]", " ", FILLER.sub(" ", text)).split())
    words = core.split()
    filters.preferred_colors = sorted({w.replace("grey", "gray") for w in words if w in KNOWN_COLORS})
    for category, keys in KNOWN_CATEGORIES.items():
        if any(re.search(rf"\b{re.escape(k)}s?\b", core) for k in keys):
            filters.categories.append(category)
    # Product names and compatibility hints often contain brand terms. Keep
    # incidental matches in retrieval text. Only explicit restrictions are hard.
    for match in re.finditer(r"\b(?:only(?:\s+brand)?\s+|brand\s*[:=]\s*|brand\s+)([\w.-]+(?:\s+[\w.-]+){0,3})", lower):
        tokens = match[1].split()
        for end in range(len(tokens), 0, -1):
            name = " ".join(tokens[:end]).rstrip(".")
            if name in known_brands or (end == 1 and match[0].startswith("brand")):
                filters.include_brands.append(name)
                break
    for match in re.finditer(r"\b([\w.-]+)\s+only\b", lower):
        if match[1] in known_brands:
            filters.include_brands.append(match[1])

    prior = prior_slots
    if (prior and prior.filters.categories and filters.categories
            and set(prior.filters.categories).isdisjoint(filters.categories)):
        prior = None
    soft = [kw for kw in SOFT_PREF_KEYWORDS if kw in core]
    subject = core
    for modifier in soft + filters.preferred_colors + filters.include_brands:
        subject = re.sub(rf"\b{re.escape(modifier)}\b", " ", subject)
    follow_up = bool(prior and prior.core_query and not subject.strip())
    if follow_up:
        core = prior.core_query
    merged = merge_filters(prior.filters if prior else None, filters)
    if filters.include_brands:
        merged.include_brands = list(dict.fromkeys(filters.include_brands))
    if clear_budget:
        merged.min_price, merged.max_price = filters.min_price, filters.max_price
    merged.exclude_colors = [c for c in merged.exclude_colors if c not in allowed]
    merged.preferred_colors = [c for c in merged.preferred_colors if c not in merged.exclude_colors]
    merged.include_brands = [b for b in merged.include_brands if b not in merged.exclude_brands]
    conflict = (merged.min_price is not None and merged.max_price is not None
                and merged.min_price > merged.max_price)
    question = ""
    if conflict:
        question = "The price bounds conflict. Which price range should I use?"
    elif not core:
        question = "What type of product are you looking for?"
    scenario = re.search(r"\bfor\s+([a-z0-9 -]{3,30})", core)
    return ExtractedSlots(
        core_query=core, rewritten_queries=[core] if core else [], filters=merged,
        usage_scenario=scenario[1].strip() if scenario else (prior.usage_scenario if prior else ""),
        soft_preferences=list(dict.fromkeys((prior.soft_preferences if prior else []) + soft)),
        needs_clarification=bool(question), clarification_question=question,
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

        # A single bounded store owns conversation state. Graph runs are stateless.
        self._session_slots = TTLCache(maxsize=4096, ttl=settings.agent.session_ttl_seconds)
        self._idempotency_cache = TTLCache(maxsize=4096, ttl=settings.agent.session_ttl_seconds)
        self._session_locks = [asyncio.Lock() for _ in range(256)]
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
                # The model may enrich a request but cannot remove explicit constraints.
                rules = rule_extract_slots(message, self.known_brands, prior_slots)
                merged = merge_filters(raw_filters, rules.filters)
                if rules.filters.categories:
                    merged.categories = rules.filters.categories
                merged.include_brands = rules.filters.include_brands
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
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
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
                    "Select from these items. Output only [product_id] tags in preferred order, without prose.\n"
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
            return reply, {"prompt_tokens": 0, "completion_tokens": 0}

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
            try:
                await self.feature_store.upsert_agent_preferences(
                    state["user_id"],
                    {
                        "preferred_brands": slots.filters.include_brands,
                        "preferred_colors": slots.filters.preferred_colors,
                        "soft_preferences": slots.soft_preferences,
                        "last_budget_max": slots.filters.max_price,
                    },
                )
            except Exception as exc:
                reasons.append(f"preference_write_failed:{type(exc).__name__}")

            elapsed = (time.perf_counter() - t0) * 1000.0
            return {
                "reply": grounding.safe_reply,
                "reply_regenerated": grounding.regenerated,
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
        return graph.compile()

    async def shop(self, req: AgentShopRequest) -> AgentShopResponse:
        if req.user_id == "guest" and req.session_id == "default-session":
            req = req.model_copy(update={"session_id": uuid4().hex})
        key = (req.user_id, req.session_id)
        async with self._session_locks[hash(key) % len(self._session_locks)]:
            return await self._shop_locked(req, key)

    async def _shop_locked(self, req: AgentShopRequest, key: tuple[str, str]) -> AgentShopResponse:
        trace_id = TRACE_ID_CTX.get()
        if trace_id == "-":
            trace_id = uuid4().hex[:16]
        request_id = req.request_id or uuid4().hex[:16]

        # Idempotent replay by request_id (ported from AgentChat RunService)
        idem_key = (*key, request_id)
        if req.request_id and idem_key in self._idempotency_cache:
            cached_resp = self._idempotency_cache[idem_key].model_copy(deep=True)
            cached_resp.trace_id = trace_id
            return cached_resp

        t0 = time.perf_counter()
        prior_slots = self._session_slots.get(key)
        decision = route_intent(req.message, has_prior_session=prior_slots is not None, force_lane=req.force_lane)

        slots = rule_extract_slots(req.message, self.known_brands, prior_slots)
        if slots.needs_clarification:
            self._session_slots[key] = slots
            resp = AgentShopResponse(
                trace_id=trace_id, session_id=req.session_id, request_id=request_id, lane=decision.lane,
                fallback_level=FallbackLevel.L0_FULL, slots=slots, reply=slots.clarification_question,
                latency=StageLatency(total_ms=(time.perf_counter() - t0) * 1000))
            if req.request_id:
                self._idempotency_cache[idem_key] = resp
            return resp

        # Fast-lane short-circuit for simple head queries (saves LLM latency & tokens!)
        if decision.lane == LaneType.FAST:
            serve_resp = await self.mixer.serve(
                ServeRequest(
                    user_id=req.user_id,
                    query=slots.core_query,
                    filters=slots.filters,
                    soft_preferences={"preferred_colors": slots.filters.preferred_colors,
                                      "soft_preferences": slots.soft_preferences},
                    top_k=req.top_k,
                    enable_ads=req.enable_ads,
                    enable_mmr=True,
                ),
                endpoint="/v1/agent/shop:fast_direct",
            )
            self._session_slots[key] = slots
            reply = build_grounded_fallback_reply(slots.core_query, serve_resp.items, degraded=False)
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
        final_state = await self._graph.ainvoke(initial_state)

        slots = ExtractedSlots.model_validate(final_state["slots"])
        self._session_slots[key] = slots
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
            reply_regenerated=bool(final_state.get("reply_regenerated", False)),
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
