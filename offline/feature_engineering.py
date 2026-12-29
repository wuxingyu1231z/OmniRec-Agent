"""Unified Offline-Online Feature Generation (FG) Extractor.

Both offline model training and online Fast-Lane serving import this module
and read configs/feature_spec.yaml so feature order, clipping, and defaults
remain bit-for-bit consistent (zero training-serving skew).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    if not text:
        return []
    return TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class FeatureSpecItem:
    name: str
    dtype: str
    default: float
    clip_min: float
    clip_max: float


class FeatureSpec:
    def __init__(self, spec_path: str | Path) -> None:
        self.path = Path(spec_path)
        with self.path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        self.version: str = raw["version"]
        self.dense_items: list[FeatureSpecItem] = [
            FeatureSpecItem(
                name=item["name"],
                dtype=item.get("dtype", "float32"),
                default=float(item.get("default", 0.0)),
                clip_min=float(item["clip"][0]),
                clip_max=float(item["clip"][1]),
            )
            for item in raw["dense_features"]
        ]
        self.feature_names: list[str] = [item.name for item in self.dense_items]
        self.history_len: int = int(raw["sequence_features"]["history_len"])
        self.embedding_dim: int = int(raw["sequence_features"]["embedding_dim"])

    @property
    def num_dense_features(self) -> int:
        return len(self.dense_items)


def _clip(value: float, lo: float, hi: float) -> float:
    if math.isnan(value) or math.isinf(value):
        return lo
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def default_budget(avg_price: float) -> float:
    return max(1.0, round(float(avg_price) * 1.35, 2))


def extract_dense_feature_dict(
    query: str,
    product: Mapping[str, Any],
    user_profile: Mapping[str, Any],
    bm25_score: float = 0.0,
    dense_cosine: float = 0.0,
    budget_max: float | None = None,
    seq_last3_cosine: float = 0.0,
    agent_preferences: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Compute raw dense features for a single (query, user, item) tuple."""
    q_tokens = tokenize(query)
    q_set = set(q_tokens)
    title = str(product.get("title", "") or "")
    t_tokens = tokenize(title)
    t_set = set(t_tokens)
    desc_tokens = set(tokenize(f"{product.get('bullet_point', '')} {product.get('description', '')}"))
    brand = str(product.get("brand", "") or "").lower()
    color = str(product.get("color", "") or "").lower()
    category = str(product.get("category", "") or "").lower()

    # Weighted query coverage across title (0.75) + exact phrase bonus (0.15) + body coverage (0.10)
    title_cov = (len(q_set & t_set) / max(len(q_set), 1)) if q_set else 0.0
    body_cov = (len(q_set & desc_tokens) / max(len(q_set), 1)) if q_set else 0.0
    phrase_bonus = 1.0 if (query.strip() and query.strip().lower() in title.lower()) else 0.0
    overlap = min(1.0, 0.75 * title_cov + 0.15 * phrase_bonus + 0.10 * body_cov)
    # Token precision in title (penalizes keyword-stuffed irrelevant titles)
    title_char_ratio = (len(q_set & t_set) / max(len(t_set), 1)) * 5.0 if t_set else 0.0
    brand_match = 1.0 if brand and brand != "generic" and brand in query.lower() else 0.0
    color_match = 1.0 if color and color != "unknown" and color in query.lower() else 0.0

    price = float(product.get("price", 49.99) or 49.99)
    effective_budget = budget_max if budget_max is not None else default_budget(user_profile.get("avg_price", 60.0))
    price_ratio_to_budget = price / max(effective_budget, 1.0)

    review_count = max(float(product.get("review_count", 0) or 0), 0.0)
    log_review_count = math.log1p(review_count)
    rating_norm = float(product.get("rating", 4.0) or 4.0) / 5.0
    price_log = math.log1p(max(price, 0.0))

    item_hist_ctr = float(product.get("item_hist_ctr", 0.05) or 0.05)
    item_hist_cvr = float(product.get("item_hist_cvr", 0.02) or 0.02)
    is_ad = 1.0 if bool(product.get("is_ad", False)) else 0.0

    cat_aff_map = user_profile.get("cat_affinity") or {}
    brand_aff_map = user_profile.get("brand_affinity") or {}
    user_cat_affinity = float(cat_aff_map.get(category) or 0.0)
    user_brand_affinity = float(brand_aff_map.get(brand) or 0.0)

    user_avg_price = float(user_profile.get("avg_price", 60.0) or 60.0)
    user_price_delta = (price - user_avg_price) / max(user_avg_price, 10.0)

    agent_pref_match = 0.0
    if agent_preferences:
        pref_brands = {str(b).lower() for b in agent_preferences.get("preferred_brands", [])}
        pref_keywords = {str(k).lower() for k in agent_preferences.get("soft_preferences", [])}
        pref_colors = {str(c).lower() for c in agent_preferences.get("preferred_colors", [])}
        hits = 0.0
        if brand in pref_brands:
            hits += 0.4
        if color in pref_colors:
            hits += 0.3
        if pref_keywords:
            text_blob = f"{title} {product.get('description', '')} {product.get('bullet_point', '')}".lower()
            kw_hits = sum(1 for kw in pref_keywords if kw and kw in text_blob)
            hits += 0.3 * (kw_hits / len(pref_keywords))
        agent_pref_match = min(hits, 1.0)

    return {
        "bm25_score_norm": math.log1p(max(float(bm25_score), 0.0)),
        "dense_cosine": float(dense_cosine),
        "title_exact_overlap": float(overlap),
        "title_char_ratio": float(title_char_ratio),
        "brand_match": float(brand_match),
        "color_match": float(color_match),
        "price_ratio_to_budget": float(price_ratio_to_budget),
        "log_review_count": float(log_review_count),
        "rating_norm": float(rating_norm),
        "price_log": float(price_log),
        "item_hist_ctr": float(item_hist_ctr),
        "item_hist_cvr": float(item_hist_cvr),
        "is_ad": float(is_ad),
        "user_cat_affinity": float(user_cat_affinity),
        "user_brand_affinity": float(user_brand_affinity),
        "user_price_delta": float(user_price_delta),
        "seq_last3_cosine": float(seq_last3_cosine),
        "agent_pref_match": float(agent_pref_match),
    }


def vectorize_feature_dicts(
    spec: FeatureSpec,
    feature_dicts: Sequence[Mapping[str, float]],
) -> np.ndarray:
    """Convert feature dicts into a float32 matrix strictly adhering to FeatureSpec."""
    n = len(feature_dicts)
    d = spec.num_dense_features
    mat = np.zeros((n, d), dtype=np.float32)
    for row_idx, fd in enumerate(feature_dicts):
        for col_idx, item in enumerate(spec.dense_items):
            val = float(fd.get(item.name, item.default))
            mat[row_idx, col_idx] = _clip(val, item.clip_min, item.clip_max)
    return mat
