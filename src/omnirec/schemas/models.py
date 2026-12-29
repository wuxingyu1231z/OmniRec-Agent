from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class FallbackLevel(str, Enum):
    L0_FULL = "L0_FULL"
    L1_NO_AGENT = "L1_NO_AGENT"
    L2_LITE_RANK = "L2_LITE_RANK"
    L3_STATIC_FALLBACK = "L3_STATIC_FALLBACK"


class LaneType(str, Enum):
    FAST = "fast"
    SLOW_AGENT = "slow_agent"


class HardFilters(BaseModel):
    min_price: float | None = Field(default=None, ge=0.0)
    max_price: float | None = Field(default=None, ge=0.0)
    categories: list[str] = Field(default_factory=list)
    include_brands: list[str] = Field(default_factory=list)
    exclude_brands: list[str] = Field(default_factory=list)
    exclude_keywords: list[str] = Field(default_factory=list)
    exclude_colors: list[str] = Field(default_factory=list)
    preferred_colors: list[str] = Field(default_factory=list)
    min_rating: float | None = Field(default=None, ge=0.0, le=5.0)
    in_stock_only: bool = True


class ProductItem(BaseModel):
    product_id: str
    title: str
    description: str = ""
    bullet_point: str = ""
    brand: str = "generic"
    color: str = "unknown"
    category: str = "general"
    price: float = 49.99
    rating: float = 4.2
    review_count: int = 100
    stock: int = 50
    item_hist_ctr: float = 0.06
    item_hist_cvr: float = 0.025
    is_ad: bool = False
    ad_bid: float = 0.0
    ad_daily_budget: float = 0.0
    ad_quality_score: float = 1.0


class RankedItem(BaseModel):
    product_id: str
    title: str
    brand: str
    category: str
    color: str
    price: float
    rating: float
    review_count: int
    is_ad: bool = False
    recall_sources: list[str] = Field(default_factory=list)
    bm25_score: float = 0.0
    dense_score: float = 0.0
    relevance_score: float = 0.0
    pctr: float = 0.0
    pcvr: float = 0.0
    ecpm: float = 0.0
    actual_cpc: float = 0.0
    final_score: float = 0.0
    position: int = 0


class StageLatency(BaseModel):
    hydrate_ms: float = 0.0
    recall_ms: float = 0.0
    filter_ms: float = 0.0
    score_ms: float = 0.0
    rerank_ms: float = 0.0
    agent_ms: float = 0.0
    total_ms: float = 0.0


class ServeRequest(BaseModel):
    user_id: str = Field(default="guest", min_length=1, max_length=128)
    query: str = Field(default="", max_length=512)
    top_k: int = Field(default=10, ge=1, le=50)
    filters: HardFilters = Field(default_factory=HardFilters)
    rewritten_queries: list[str] = Field(default_factory=list)
    soft_preferences: dict[str, Any] = Field(default_factory=dict)
    enable_ads: bool = True
    enable_mmr: bool = True
    use_cache: bool = True
    force_lane: Literal["auto", "fast", "agent"] = "auto"


class ServeResponse(BaseModel):
    trace_id: str
    lane: LaneType
    fallback_level: FallbackLevel
    cache_hit: Literal["miss", "l1", "l2", "singleflight", "negative"] = "miss"
    degraded_reasons: list[str] = Field(default_factory=list)
    items: list[RankedItem] = Field(default_factory=list)
    total_candidates_recalled: int = 0
    ad_count: int = 0
    total_ecpm: float = 0.0
    latency: StageLatency = Field(default_factory=StageLatency)


class AgentShopRequest(BaseModel):
    user_id: str = Field(default="guest", min_length=1, max_length=128)
    session_id: str = Field(default="default-session", min_length=1, max_length=128)
    request_id: str | None = Field(default=None, max_length=128)
    message: str = Field(..., min_length=1, max_length=1024)
    top_k: int = Field(default=6, ge=1, le=20)
    enable_ads: bool = True
    force_lane: Literal["auto", "fast", "agent"] = "auto"


class ExtractedSlots(BaseModel):
    core_query: str = ""
    rewritten_queries: list[str] = Field(default_factory=list)
    filters: HardFilters = Field(default_factory=HardFilters)
    usage_scenario: str = ""
    soft_preferences: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str = ""


class AgentShopResponse(BaseModel):
    trace_id: str
    session_id: str
    request_id: str
    lane: LaneType
    fallback_level: FallbackLevel
    degraded_reasons: list[str] = Field(default_factory=list)
    slots: ExtractedSlots
    items: list[RankedItem] = Field(default_factory=list)
    reply: str
    grounded_sku_verified: bool = True
    reply_regenerated: bool = False
    grounded_sku_ids: list[str] = Field(default_factory=list)
    rejected_hallucinated_ids: list[str] = Field(default_factory=list)
    latency: StageLatency = Field(default_factory=StageLatency)
    token_usage: dict[str, int] = Field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})


class FeedbackEvent(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=128)
    product_id: str = Field(..., min_length=1, max_length=128)
    event_type: Literal["impression", "click", "add_to_cart", "purchase", "dislike"]
    query: str = ""
    is_ad: bool = False
    price: float | None = None


class ChaosRule(BaseModel):
    dependency: Literal["llm", "vector_recall", "onnx_ranker", "redis", "feature_store"]
    enabled: bool = False
    latency_ms: float = Field(default=0.0, ge=0.0, le=15000.0)
    error_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    force_error: bool = False
