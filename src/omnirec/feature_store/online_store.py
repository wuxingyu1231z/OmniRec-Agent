"""Online Feature Store (real-time user sequences, ad frequency caps, and Agent preferences)."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from omnirec.infra.chaos import ChaosController
from omnirec.schemas.models import FeedbackEvent


@dataclass
class UserOnlineProfile:
    user_id: str
    recent_item_ids: list[str] = field(default_factory=list)
    cat_affinity: dict[str, float] = field(default_factory=dict)
    brand_affinity: dict[str, float] = field(default_factory=dict)
    avg_price: float = 65.0
    disliked_ids: set[str] = field(default_factory=set)
    ad_impressions: dict[str, int] = field(default_factory=dict)
    agent_preferences: dict[str, Any] = field(default_factory=dict)
    updated_at: float = field(default_factory=time.time)

    def to_feature_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "recent_item_ids": list(self.recent_item_ids),
            "cat_affinity": dict(self.cat_affinity),
            "brand_affinity": dict(self.brand_affinity),
            "avg_price": self.avg_price,
            "disliked_ids": list(self.disliked_ids),
            "agent_preferences": dict(self.agent_preferences),
        }


class OnlineFeatureStore:
    """In-memory + optional Redis-backed Online Feature Store supporting real-time feedback closure."""

    def __init__(self, chaos: ChaosController | None = None, redis_url: str = "") -> None:
        self._users: dict[str, UserOnlineProfile] = {}
        self._ad_spend: dict[str, float] = defaultdict(float)
        self.chaos = chaos
        self.redis_url = redis_url
        self._redis: Any = None

    async def initialize(self, users_parquet_path: Path | None = None) -> None:
        if users_parquet_path and users_parquet_path.exists():
            df = pd.read_parquet(users_parquet_path)
            for row in df.itertuples(index=False):
                uid = str(row.user_id)
                self._users[uid] = UserOnlineProfile(
                    user_id=uid,
                    recent_item_ids=[str(x) for x in list(row.recent_item_ids)],
                    cat_affinity={str(k): float(v) for k, v in dict(row.cat_affinity).items() if v is not None},
                    brand_affinity={str(k): float(v) for k, v in dict(row.brand_affinity).items() if v is not None},
                    avg_price=float(row.avg_price),
                )
        if self.redis_url:
            try:
                import redis.asyncio as aioredis

                client = aioredis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=0.5, socket_timeout=0.3)
                await client.ping()
                self._redis = client
            except Exception:
                self._redis = None

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.close()
            self._redis = None

    def local_profile(self, user_id: str) -> UserOnlineProfile:
        """Honor locally known dislikes even when remote hydration fails."""
        return self._users.get(user_id) or UserOnlineProfile(user_id=user_id)

    async def get_user_profile(self, user_id: str) -> UserOnlineProfile:
        if self.chaos:
            await self.chaos.maybe_inject("feature_store")
        prof = self._users.get(user_id)
        if prof is not None:
            return prof
        if self._redis is not None:
            try:
                raw = await self._redis.get(f"omnirec:uprof:{user_id}")
                if raw:
                    data = json.loads(raw)
                    prof = UserOnlineProfile(
                        user_id=user_id,
                        recent_item_ids=data.get("recent_item_ids", []),
                        cat_affinity=data.get("cat_affinity", {}),
                        brand_affinity=data.get("brand_affinity", {}),
                        avg_price=float(data.get("avg_price", 65.0)),
                        disliked_ids=set(data.get("disliked_ids", [])),
                        agent_preferences=data.get("agent_preferences", {}),
                    )
                    self._users[user_id] = prof
                    return prof
            except Exception:
                pass
        prof = UserOnlineProfile(user_id=user_id)
        self._users[user_id] = prof
        return prof

    async def record_feedback(self, event: FeedbackEvent, product_meta: dict[str, Any] | None = None) -> UserOnlineProfile:
        prof = await self.get_user_profile(event.user_id)
        pid = event.product_id
        weight_map = {"impression": 0.0, "click": 0.15, "add_to_cart": 0.30, "purchase": 0.45, "dislike": -0.35}
        delta = weight_map[event.event_type]

        if event.event_type == "dislike":
            prof.disliked_ids.add(pid)
            if pid in prof.recent_item_ids:
                prof.recent_item_ids.remove(pid)
        elif event.event_type in {"click", "add_to_cart", "purchase"}:
            prof.disliked_ids.discard(pid)
            prof.recent_item_ids = [pid] + [x for x in prof.recent_item_ids if x != pid]
            prof.recent_item_ids = prof.recent_item_ids[:20]

        if event.is_ad and event.event_type == "impression":
            prof.ad_impressions[pid] = prof.ad_impressions.get(pid, 0) + 1

        if product_meta:
            cat = str(product_meta.get("category", "")).lower()
            brand = str(product_meta.get("brand", "")).lower()
            price = float(event.price if event.price is not None else product_meta.get("price", prof.avg_price))
            if cat and delta != 0.0:
                prof.cat_affinity[cat] = float(max(0.0, min(1.0, prof.cat_affinity.get(cat, 0.0) + delta)))
            if brand and delta != 0.0:
                prof.brand_affinity[brand] = float(max(0.0, min(1.0, prof.brand_affinity.get(brand, 0.0) + delta)))
            if delta > 0:
                prof.avg_price = round(0.8 * prof.avg_price + 0.2 * price, 2)

        prof.updated_at = time.time()
        await self._persist_profile(prof)
        return prof

    async def upsert_agent_preferences(self, user_id: str, prefs: dict[str, Any]) -> UserOnlineProfile:
        prof = await self.get_user_profile(user_id)
        merged = dict(prof.agent_preferences)
        for key, val in prefs.items():
            if isinstance(val, list):
                existing = list(merged.get(key, []))
                for item in val:
                    if item not in existing:
                        existing.append(item)
                merged[key] = existing[-12:]
            elif val is not None and val != "":
                merged[key] = val
        prof.agent_preferences = merged
        prof.updated_at = time.time()
        await self._persist_profile(prof)
        return prof

    def record_ad_impression_batch(self, user_id: str, ad_items: list[tuple[str, float]]) -> None:
        prof = self._users.setdefault(user_id, UserOnlineProfile(user_id=user_id))
        for pid, cpc in ad_items:
            prof.ad_impressions[pid] = prof.ad_impressions.get(pid, 0) + 1
            self._ad_spend[pid] += max(cpc * 0.05, 0.0)

    def get_ad_pacing_factor(self, product_id: str, daily_budget: float) -> float:
        if daily_budget <= 0:
            return 0.0
        spent = self._ad_spend.get(product_id, 0.0)
        remaining_ratio = max(0.0, 1.0 - spent / daily_budget)
        if remaining_ratio <= 0.02:
            return 0.0
        return round(0.5 + 0.5 * remaining_ratio, 3)

    async def _persist_profile(self, prof: UserOnlineProfile) -> None:
        if self._redis is not None:
            try:
                await self._redis.set(f"omnirec:uprof:{prof.user_id}", json.dumps(prof.to_feature_dict()), ex=3600)
            except Exception:
                pass
