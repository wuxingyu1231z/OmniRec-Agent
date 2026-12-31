"""White-box Heuristic Ranker v3 (Evolvable Target for Heuristic Learning).

Hypothesis v3 (grounded in v2 fit-split error diagnosis):
  1. Accessory / compatibility / replacement penalty with pool cross-check:
     When the query does NOT ask for an accessory (case, cover, protector, replacement,
     compatible, cable, adapter, etc.) AND the candidate pool contains genuine non-accessory
     items, penalize accessory/compatibility-stuffed titles (fixes phone cases outranking
     smartphones, power supplies outranking consoles).
  2. Head-noun anchor matching: boost candidates matching the final non-demographic
     product-type noun in the query (e.g., `bed` in `john deere toddler bed`, `backpack`
     in `travelon crossbody backpack`, `shoes` in `steampunk shoes`).
  3. Compound-word bigram matching: check both `a b` and concatenated `ab` (e.g.,
     `tail gate` -> `tailgate`, `smart watch` -> `smartwatch`).
  4. Replace coarse inferred-category bonus with continuous `dense_gap_to_top1`
     so candidates far below the query's semantic ceiling are cleanly demoted.
"""
from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SOFT_NEG_RE = re.compile(r"\b(?:without|no)\s+([a-z]{3,})")
_MODEL_NUM_RE = re.compile(r"\d{2,5}")

_STOPWORDS = frozenset(
    {
        "for", "the", "and", "with", "without", "no", "not", "in", "on", "of",
        "to", "a", "an", "by", "from", "or", "as", "at", "is", "it", "be",
        "this", "that", "your", "my", "our", "all",
    }
)
_DEMOGRAPHIC_MODIFIERS = frozenset(
    {
        "men", "mens", "man", "women", "womens", "woman", "boys", "boy",
        "girls", "girl", "kids", "kid", "toddler", "baby", "adult", "youth",
    }
)
_ACCESSORY_NOUNS = (
    "case", "cover", "protector", "replacement", "charger", "cable",
    "adapter", "sleeve", "shell", "skin", "mount", "holder", "strap",
    "screen protector", "power supply", "lens", "decal", "sticker",
)
# Preserve the original space-prefix match, including plural forms like "cases".
_ACC_TITLE_RE = re.compile(" (?:" + "|".join(map(re.escape, _ACCESSORY_NOUNS)) + ")")
_COMPAT_PHRASES = ("compatible with", "compatible for", "replacement for", "fits for")


def _zscore(x: np.ndarray) -> np.ndarray:
    std = float(np.std(x))
    if std < 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - float(np.mean(x))) / std, -3.0, 3.0).astype(np.float32)


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def score_candidates(
    query: str,
    dense_x: np.ndarray,
    candidates: Sequence[dict[str, Any]],
) -> np.ndarray:
    """v3: v2 + accessory cross-check penalty + head-noun anchor + compound bigrams."""
    n = len(candidates)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)

    q_lower = (query or "").lower()
    q_tokens = _TOKEN_RE.findall(q_lower)

    neg_raw = _SOFT_NEG_RE.findall(q_lower)
    neg_stems = {_stem(t) for t in neg_raw if t not in _STOPWORDS and not t.endswith("ing")}

    pos_tokens: list[str] = []
    seen_pos: set[str] = set()
    for t in q_tokens:
        st = _stem(t)
        if t in _STOPWORDS or st in neg_stems or st in seen_pos:
            continue
        seen_pos.add(st)
        pos_tokens.append(t)

    # Head noun: last positive token that is not a demographic modifier and not pure digits
    head_stem = ""
    for t in reversed(pos_tokens):
        if t not in _DEMOGRAPHIC_MODIFIERS and not t.isdigit() and len(t) >= 3:
            head_stem = _stem(t)
            break

    # Adjacent bigrams + concatenated compound form (e.g., 'tail gate' -> 'tailgate')
    bigram_pairs = [
        (f"{pos_tokens[i]} {pos_tokens[i + 1]}", f"{pos_tokens[i]}{pos_tokens[i + 1]}")
        for i in range(len(pos_tokens) - 1)
    ]

    q_nums = {m for m in _MODEL_NUM_RE.findall(q_lower) if len(m) >= 2}
    q_model_nums = {m for m in q_nums if len(m) >= 3}

    # Only apply accessory penalty if query itself does not request an accessory/compatibility item
    q_wants_acc = any(w in q_lower for w in _ACCESSORY_NOUNS) or "compatible" in q_lower or "for " in q_lower

    rrf = np.empty(n, dtype=np.float32)
    dual_hit = np.zeros(n, dtype=np.float32)
    brand_fuzzy = np.zeros(n, dtype=np.float32)
    neg_penalty = np.zeros(n, dtype=np.float32)
    num_match = np.zeros(n, dtype=np.float32)
    bigram_hit = np.zeros(n, dtype=np.float32)
    head_hit = np.zeros(n, dtype=np.float32)
    acc_flag = np.zeros(n, dtype=np.float32)
    blobs: list[str] = []

    long_pos = [t for t in pos_tokens if len(t) >= 4]
    for i, c in enumerate(candidates):
        rrf[i] = float(c.get("rrf_score", 0.0) or 0.0)
        srcs = c.get("recall_sources") or ()
        if "bm25" in srcs and "dense" in srcs:
            dual_hit[i] = 1.0

        title_l = str(c.get("title", "") or "").lower()
        brand_l = str(c.get("brand", "") or "").lower()
        blob = f"{title_l} {brand_l}"
        blobs.append(blob)

        if head_stem and head_stem in blob:
            head_hit[i] = 1.0

        if bigram_pairs:
            b_hits = sum(1 for sp, cp in bigram_pairs if sp in title_l or (len(cp) >= 6 and cp in title_l))
            if b_hits:
                bigram_hit[i] = b_hits / len(bigram_pairs)

        if q_nums:
            t_nums = set(_MODEL_NUM_RE.findall(title_l))
            if q_nums & t_nums:
                num_match[i] = 1.0
            elif q_model_nums and any(len(tn) >= 3 for tn in t_nums):
                num_match[i] = -0.35

        if not q_wants_acc:
            has_compat = any(p in title_l for p in _COMPAT_PHRASES) or title_l.startswith("for ")
            has_acc_noun = _ACC_TITLE_RE.search(" " + title_l) is not None
            if has_compat and has_acc_noun:
                acc_flag[i] = 1.0
            elif has_compat or has_acc_noun:
                acc_flag[i] = 0.6

        if brand_l and brand_l != "generic":
            for bt in _TOKEN_RE.findall(brand_l):
                if len(bt) < 4:
                    continue
                for qt in long_pos:
                    if bt == qt or (len(qt) >= 5 and (bt.startswith(qt) or qt.startswith(bt))):
                        brand_fuzzy[i] = 1.0
                        break
                if brand_fuzzy[i] > 0.0:
                    break

        if neg_stems:
            for nt in neg_stems:
                if nt in title_l:
                    safe = (
                        f"no {nt}" in title_l
                        or f"not {nt}" in title_l
                        or f"non {nt}" in title_l
                        or f"non-{nt}" in title_l
                        or f"without {nt}" in title_l
                        or f"{nt} free" in title_l
                        or f"{nt}-free" in title_l
                    )
                    if not safe:
                        neg_penalty[i] = 1.0
                        break

    # Pool cross-check for accessory penalty: only penalize if >= 20% of pool are non-accessories
    if not q_wants_acc and float(np.mean(acc_flag == 0.0)) < 0.20:
        acc_flag[:] = 0.0

    # In-pool IDF-weighted positive token coverage & rarest-token hit
    idf_cov = np.zeros(n, dtype=np.float32)
    rare_hit = np.zeros(n, dtype=np.float32)
    if pos_tokens:
        num_t = len(pos_tokens)
        hit_mat = np.zeros((n, num_t), dtype=np.float32)
        for j, tok in enumerate(pos_tokens):
            st = _stem(tok)
            prefix = tok[:5] if len(tok) >= 6 else st
            for i, blob in enumerate(blobs):
                if st in blob or (len(prefix) >= 5 and prefix in blob):
                    hit_mat[i, j] = 1.0
        df = hit_mat.sum(axis=0)
        idf = np.log((n + 1.0) / (df + 1.0)).astype(np.float32) + 0.5
        idf_sum = float(idf.sum())
        if idf_sum > 1e-6:
            idf_cov = (hit_mat @ idf) / idf_sum
        present = np.where(df > 0)[0]
        if len(present) > 0:
            rarest_j = int(present[np.argmin(df[present])])
            rare_hit = hit_mat[:, rarest_j]

    bm25_raw = np.clip(dense_x[:, 0], 0.0, 10.0)
    dense_raw = np.clip(dense_x[:, 1], -1.0, 1.0)
    overlap = dense_x[:, 2]
    precision = np.clip(dense_x[:, 3] / 5.0, 0.0, 1.0)
    brand_match = np.maximum(dense_x[:, 4], brand_fuzzy)
    color_match = dense_x[:, 5]

    dense_z = _zscore(dense_raw)
    bm25_z = _zscore(bm25_raw)
    rrf_z = _zscore(rrf)
    idf_z = _zscore(idf_cov)
    dense_gap = dense_raw - float(np.max(dense_raw))
    synergy = np.sqrt(np.clip(dense_raw, 0.0, 1.0) * np.clip(bm25_raw / 4.5, 0.0, 1.0))

    score = (
        0.34 * dense_z
        + 0.16 * bm25_z
        + 0.08 * rrf_z
        + 0.13 * idf_z
        + 0.55 * np.clip(dense_raw, 0.0, 1.0)
        + 0.25 * dense_gap
        + 0.26 * synergy
        + 0.17 * idf_cov
        + 0.06 * rare_hit
        + 0.10 * head_hit
        + 0.10 * overlap
        + 0.07 * precision
        + 0.09 * bigram_hit
        + 0.18 * num_match
        + 0.17 * brand_match
        + 0.03 * color_match
        + 0.06 * dual_hit
        - 0.16 * acc_flag
        - 0.10 * neg_penalty
    )
    return score.astype(np.float32)
