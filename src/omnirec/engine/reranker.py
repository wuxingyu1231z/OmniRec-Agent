"""Commercial Ad-Organic Blending (eCPM + GSP Auction) and MMR Diversity Re-ranking."""
from __future__ import annotations

from typing import Any

import numpy as np


def compute_ad_ecpm(
    pctr: float,
    pcvr: float,
    bid: float,
    quality_score: float,
    pacing_factor: float,
    ecpm_alpha: float = 0.65,
) -> float:
    """eCPM = 1000 * pCTR * (alpha + (1 - alpha) * pCVR) * Bid * Quality * Pacing."""
    effective_rate = max(pctr, 0.001) * (ecpm_alpha + (1.0 - ecpm_alpha) * max(pcvr, 0.001))
    return round(1000.0 * effective_rate * max(bid, 0.0) * max(quality_score, 0.1) * max(pacing_factor, 0.0), 4)


def mmr_diversify(
    candidates: list[dict[str, Any]],
    embeddings: np.ndarray,
    pid_to_idx: dict[str, int],
    top_k: int,
    mmr_lambda: float = 0.78,
    brand_window_size: int = 3,
) -> list[dict[str, Any]]:
    """Vectorized Maximal Marginal Relevance (MMR) re-ranking with brand-window dispersion."""
    n = len(candidates)
    if n == 0 or top_k <= 0:
        return []
    dim = embeddings.shape[1]
    cand_vecs = np.zeros((n, dim), dtype=np.float32)
    rel_scores = np.zeros((n,), dtype=np.float32)
    brands: list[str] = []
    for i, c in enumerate(candidates):
        rel_scores[i] = float(c["final_score"])
        brands.append(str(c["product"].get("brand", "")).lower())
        p_idx = pid_to_idx.get(str(c["product_id"]))
        if p_idx is not None:
            cand_vecs[i] = embeddings[p_idx]

    available = np.ones((n,), dtype=bool)
    max_sim = np.zeros((n,), dtype=np.float32)
    selected_indices: list[int] = []
    k = min(top_k, n)

    # Min-max normalize relevance scores to [0, 1] so MMR trade-off is scale-invariant
    r_min = float(np.min(rel_scores))
    r_max = float(np.max(rel_scores))
    norm_rel = (rel_scores - r_min) / (r_max - r_min) if (r_max - r_min) > 1e-6 else np.ones_like(rel_scores)

    for _ in range(k):
        recent_brands = (
            {brands[idx] for idx in selected_indices[-max(brand_window_size - 1, 0) :]}
            if (brand_window_size > 1 and selected_indices)
            else set()
        )
        scores = mmr_lambda * norm_rel - (1.0 - mmr_lambda) * max_sim
        if recent_brands:
            for i in range(n):
                if available[i] and brands[i] in recent_brands:
                    scores[i] -= 0.03
        scores[~available] = -1e9
        best_i = int(np.argmax(scores))
        selected_indices.append(best_i)
        available[best_i] = False

        # Incremental max-similarity update via single vectorized matvec
        sims_to_best = cand_vecs @ cand_vecs[best_i]
        np.maximum(max_sim, sims_to_best, out=max_sim)

    return [candidates[i] for i in selected_indices]


def blend_organic_and_ads(
    scored_candidates: list[dict[str, Any]],
    embeddings: np.ndarray,
    pid_to_idx: dict[str, int],
    top_k: int = 10,
    enable_ads: bool = True,
    enable_mmr: bool = True,
    max_ads_per_page: int = 2,
    min_ad_spacing: int = 3,
    min_ad_relevance: float = 0.35,
    ecpm_alpha: float = 0.65,
    mmr_lambda: float = 0.78,
    brand_window_size: int = 3,
) -> list[dict[str, Any]]:
    """Combine MMR-diversified organic items with GSP-auctioned eCPM ads under industrial guardrails.

    Every eligible product can compete in organic ranking; ad-enabled products additionally
    compete in the eCPM/GSP auction for dedicated ad slots, with strict page-level SKU deduplication.
    """
    all_organic_candidates = [dict(c, is_ad_slot=False) for c in scored_candidates]
    ads_raw = [dict(c, is_ad_slot=True) for c in scored_candidates if bool(c["product"].get("is_ad", False))]

    all_organic_candidates.sort(key=lambda c: float(c["final_score"]), reverse=True)
    if enable_mmr and len(all_organic_candidates) > 1:
        ranked_organics = mmr_diversify(
            all_organic_candidates,
            embeddings=embeddings,
            pid_to_idx=pid_to_idx,
            top_k=top_k + max_ads_per_page,
            mmr_lambda=mmr_lambda,
            brand_window_size=brand_window_size,
        )
    else:
        ranked_organics = all_organic_candidates[: top_k + max_ads_per_page]

    if not enable_ads or max_ads_per_page <= 0 or not ads_raw:
        out_org = ranked_organics[:top_k]
        for pos, item in enumerate(out_org, start=1):
            item["position"] = pos
            item["is_ad_served"] = False
            item["ecpm"] = 0.0
            item["actual_cpc"] = 0.0
        return out_org

    # Filter ads by minimum relevance guardrail & compute eCPM
    eligible_ads: list[dict[str, Any]] = []
    for ad in ads_raw:
        if float(ad["relevance_score"]) < min_ad_relevance:
            continue
        prod = ad["product"]
        ecpm = compute_ad_ecpm(
            pctr=float(ad["pctr"]),
            pcvr=float(ad["pcvr"]),
            bid=float(prod.get("ad_bid", 0.0)),
            quality_score=float(prod.get("ad_quality_score", 1.0)),
            pacing_factor=float(ad.get("pacing_factor", 1.0)),
            ecpm_alpha=ecpm_alpha,
        )
        ad["ecpm"] = ecpm
        ad["is_ad_served"] = True
        eligible_ads.append(ad)

    eligible_ads.sort(key=lambda c: float(c["ecpm"]), reverse=True)

    # Generalized Second-Price (GSP) Auction pricing
    for i, ad in enumerate(eligible_ads):
        own_bid = float(ad["product"].get("ad_bid", 0.0))
        if i + 1 < len(eligible_ads):
            next_ecpm = float(eligible_ads[i + 1]["ecpm"])
            own_ecpm = max(float(ad["ecpm"]), 1e-6)
            gsp_cpc = min(own_bid, round(own_bid * (next_ecpm / own_ecpm) + 0.01, 4))
        else:
            gsp_cpc = round(max(0.05, own_bid * 0.7), 4)
        ad["actual_cpc"] = gsp_cpc

    # Insert up to max_ads_per_page ads at controlled slots respecting min_ad_spacing & SKU dedup
    chosen_ads = eligible_ads[:max_ads_per_page]
    chosen_ad_ids = {str(a["product_id"]) for a in chosen_ads}
    dedup_organics = [o for o in ranked_organics if str(o["product_id"]) not in chosen_ad_ids]
    for o in dedup_organics:
        o["is_ad_served"] = False
        o["ecpm"] = 0.0
        o["actual_cpc"] = 0.0

    ad_slots = [1 + i * max(min_ad_spacing, 2) for i in range(len(chosen_ads))]

    final_list: list[dict[str, Any]] = []
    org_iter = iter(dedup_organics)
    ad_queue = list(zip(ad_slots, chosen_ads))
    ad_ptr = 0

    for slot_idx in range(top_k):
        if ad_ptr < len(ad_queue) and slot_idx == ad_queue[ad_ptr][0]:
            final_list.append(ad_queue[ad_ptr][1])
            ad_ptr += 1
        else:
            nxt = next(org_iter, None)
            if nxt is not None:
                final_list.append(nxt)
            elif ad_ptr < len(ad_queue):
                final_list.append(ad_queue[ad_ptr][1])
                ad_ptr += 1

    # Fill any remaining slots if organic pool was shorter than top_k
    seen_ids = {str(x["product_id"]) for x in final_list}
    if len(final_list) < top_k:
        for cand in all_organic_candidates:
            pid = str(cand["product_id"])
            if pid not in seen_ids:
                cand["is_ad_served"] = False
                final_list.append(cand)
                seen_ids.add(pid)
                if len(final_list) >= top_k:
                    break

    for pos, item in enumerate(final_list[:top_k], start=1):
        item["position"] = pos
    return final_list[:top_k]


def compute_intra_list_diversity(
    product_ids: list[str],
    embeddings: np.ndarray,
    pid_to_idx: dict[str, int],
) -> float:
    """Average pairwise cosine distance (1 - cos_sim) across returned list (ILD)."""
    vecs = [embeddings[pid_to_idx[pid]] for pid in product_ids if pid in pid_to_idx]
    n = len(vecs)
    if n < 2:
        return 0.0
    mat = np.stack(vecs, axis=0)
    sim_mat = mat @ mat.T
    triu_i, triu_j = np.triu_indices(n, k=1)
    return float(np.mean(1.0 - sim_mat[triu_i, triu_j]))
