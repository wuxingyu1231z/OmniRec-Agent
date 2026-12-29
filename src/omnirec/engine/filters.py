"""Candidate Pre-Ranking Hard Filters (Price, Brand, Negative Constraints, Stock, Ad Frequency Cap)."""
from __future__ import annotations

import re
from typing import Any

from omnirec.feature_store.online_store import OnlineFeatureStore, UserOnlineProfile
from omnirec.schemas.models import HardFilters


def apply_hard_filters(
    candidates: list[dict[str, Any]],
    filters: HardFilters,
    user_profile: UserOnlineProfile,
    feature_store: OnlineFeatureStore,
    freq_cap_per_user: int = 3,
) -> list[dict[str, Any]]:
    """Enforce deterministic business, user-safety, and conversational hard constraints."""
    inc_brands = {b.lower() for b in filters.include_brands if b}
    exc_brands = {b.lower() for b in filters.exclude_brands if b}
    exc_kws = [k.lower() for k in filters.exclude_keywords if k]
    exc_colors = {c.lower() for c in filters.exclude_colors if c}
    cats = {c.lower() for c in filters.categories if c}

    kept: list[dict[str, Any]] = []
    for cand in candidates:
        prod = cand["product"]
        pid = str(cand["product_id"])

        if pid in user_profile.disliked_ids:
            continue
        if filters.in_stock_only and int(prod.get("stock", 0)) <= 0:
            continue

        price = float(prod.get("price", 0.0))
        if filters.min_price is not None and price < filters.min_price:
            continue
        if filters.max_price is not None and price > filters.max_price:
            continue

        rating = float(prod.get("rating", 0.0))
        if filters.min_rating is not None and rating < filters.min_rating:
            continue

        brand = str(prod.get("brand", "")).lower()
        color = str(prod.get("color", "")).lower()
        category = str(prod.get("category", "")).lower()

        if cats and category not in cats:
            continue
        if inc_brands and brand not in inc_brands:
            continue
        if exc_brands and brand in exc_brands:
            continue
        if exc_colors and exc_colors.intersection(re.findall(r"[a-z]+", color.replace("grey", "gray"))):
            continue
        if exc_kws:
            blob = f"{prod.get('title', '')} {prod.get('description', '')} {brand} {color}".lower()
            violated = False
            for kw in exc_kws:
                pos = blob.find(kw)
                if pos != -1:
                    # Do not falsely reject products explicitly advertising "without <kw>" or "no <kw>"
                    prefix_window = blob[max(0, pos - 12) : pos]
                    if not any(neg in prefix_window for neg in ("without ", "no ", "non-", "free ")):
                        violated = True
                        break
            if violated:
                continue

        # Commercial ad fatigue & budget pacing filter
        if bool(prod.get("is_ad", False)):
            if user_profile.ad_impressions.get(pid, 0) >= freq_cap_per_user:
                continue
            pacing = feature_store.get_ad_pacing_factor(pid, float(prod.get("ad_daily_budget", 0.0)))
            if pacing <= 0.0:
                continue
            cand["pacing_factor"] = pacing
        else:
            cand["pacing_factor"] = 1.0

        kept.append(cand)
    return kept
