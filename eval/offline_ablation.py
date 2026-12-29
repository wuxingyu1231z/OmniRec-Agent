"""Protocol v2. Evaluate retrieval, fixed-pool ranking and simulated clicks separately."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from offline.feature_engineering import tokenize
from omnirec.app_state import create_runtime
from omnirec.engine.filters import apply_hard_filters
from omnirec.engine.reranker import blend_organic_and_ads, compute_intra_list_diversity
from omnirec.engine.scorer import ONNXBatchScorer
from omnirec.schemas.models import HardFilters

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _compute_ranking_metrics(
    ranked_pids: list[str],
    rel_map: dict[str, int],
    k: int = 10,
) -> tuple[float, float, float]:
    """Return (Recall@50, NDCG@k, MRR@k)."""
    ranked_pids = list(dict.fromkeys(ranked_pids))
    positives = {pid for pid, g in rel_map.items() if g >= 2}
    recall_50 = (len(set(ranked_pids[:50]) & positives) / len(positives)) if positives else 0.0

    # MRR@k
    mrr = 0.0
    for rank_i, pid in enumerate(ranked_pids[:k], start=1):
        if rel_map.get(pid, 0) >= 2:
            mrr = 1.0 / rank_i
            break

    # NDCG@k computed against true ideal ranking in rel_map
    ideal_gains = sorted(rel_map.values(), reverse=True)[:k]
    if not ideal_gains or max(ideal_gains) <= 0:
        return recall_50, 0.0, mrr
    dcg = 0.0
    for rank_i, pid in enumerate(ranked_pids[:k], start=1):
        g = rel_map.get(pid, 0)
        dcg += (2**g - 1) / np.log2(rank_i + 1)
    idcg = sum((2**g - 1) / np.log2(rank_i + 1) for rank_i, g in enumerate(ideal_gains, start=1))
    ndcg = float(dcg / idcg) if idcg > 0 else 0.0
    return recall_50, ndcg, mrr


def click_metrics(frame: pd.DataFrame) -> dict:
    """User GAUC weighted by impressions, excluding single-class users only from GAUC."""
    valid = []
    for _, group in frame.groupby("user_id"):
        if group.clicked.nunique() == 2:
            valid.append((len(group), roc_auc_score(group.clicked, group.pred)))
    n = sum(size for size, _ in valid)
    return {
        "label_source": "simulated",
        "auc": float(roc_auc_score(frame.clicked, frame.pred)) if frame.clicked.nunique() == 2 else None,
        "user_gauc": float(sum(size * auc for size, auc in valid) / n) if n else None,
        "eligible_users": len(valid), "users": frame.user_id.nunique(),
        "eligible_rows": n, "rows": len(frame),
    }


def paired(delta: np.ndarray) -> dict:
    rng = np.random.default_rng(42)
    draws = [rng.choice(delta, size=(100, len(delta))).mean(axis=1) for _ in range(50)]
    return {"delta": float(delta.mean()), "ci95": np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist(),
            "wins": int((delta > 1e-9).sum()), "losses": int((delta < -1e-9).sum())}


async def score(scorer, features):
    rel, ctr, cvr, fused, lite, reason = await scorer.score_batch(*features, timeout_ms=30000)
    if lite:
        raise RuntimeError(f"Invalid offline measurement: {reason}")
    return rel, ctr, cvr, fused


async def evaluate(rt, test, old_models, rows):
    engine, cfg, ads = rt.recall_engine, rt.settings.ranking, rt.settings.ads
    legacy = None
    if old_models:
        legacy = ONNXBatchScorer(old_models, rt.breakers["onnx_ranker"], rt.chaos,
                                 cfg.lgbm_weight, cfg.ctr_weight, cfg.cvr_weight)
    labels = []
    for qid, group in test.groupby("query_id"):
        q, uid = str(group["query"].iloc[0]), str(group.user_id.iloc[0])
        truth = dict(zip(group.product_id.astype(str), group.esci_gain.astype(int).tolist()))
        profile = await rt.feature_store.get_user_profile(uid)
        user = profile.to_feature_dict()
        row = {"qid": int(qid), "slice": group.query_complexity.iloc[0]}
        t0 = time.perf_counter()
        found, reasons = await engine.parallel_recall(
            [q], profile.recent_item_ids, [], cfg.recall_top_k_per_channel, False, timeout_ms=30000)
        if reasons:
            raise RuntimeError(reasons)
        row["recall_ms"] = (time.perf_counter() - t0) * 1000
        bm = engine.bm25_recall([q], cfg.recall_top_k_per_channel)
        dense = await engine.dense_recall([q], cfg.recall_top_k_per_channel, timeout_ms=30000)
        for channel, ids in (("bm25", [pid for pid, _ in bm]), ("dense", [pid for pid, _ in dense]),
                             ("rrf", [c.product_id for c in found])):
            row[channel + "_recall50"] = _compute_ranking_metrics(list(dict.fromkeys(ids)), truth)[0]

        candidates = [dict(product_id=c.product_id, product=rt.products_map[c.product_id],
                           bm25_score=c.bm25_score, dense_score=c.dense_score, sources=c.sources)
                      for c in found[:2 * cfg.max_candidates_to_rank]]
        candidates = apply_hard_filters(candidates, HardFilters(), profile, rt.feature_store,
                                        ads.freq_cap_per_user)[:cfg.max_candidates_to_rank]
        ids = [c["product_id"] for c in candidates]
        row["pool"] = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        row["pool_size"] = len(ids)
        row["bm25_recovered"] = sum("bm25" not in c["sources"] and c["bm25_score"] > 0 for c in candidates)

        def features(items, budget=None):
            return rt.feature_extractor.build_batch(q, items, user, engine.embeddings, engine.pid_to_idx,
                                                    budget_max=budget)

        # Use real query-item scores for all judged pairs, including retrieval misses.
        judged_ids = group.product_id.astype(str).tolist()
        lexical = engine.bm25.get_batch_scores(tokenize(q), [engine.bm25_positions[p] for p in judged_ids])
        vec = engine._encode_single_query(q)
        judged = [dict(product_id=p, product=rt.products_map[p], bm25_score=b,
                       dense_score=float(engine.embeddings[engine.pid_to_idx[p]] @ vec))
                  for p, b in zip(judged_ids, lexical)]
        _, ctr, _, _ = await score(rt.scorer, features(judged))
        labels.append(group[["user_id", "clicked"]].assign(pred=ctr))

        def ranked(scores):
            return [ids[i] for i in np.argsort(-scores, kind="stable")]

        def record(name, pids):
            _, ndcg, mrr = _compute_ranking_metrics(pids, truth)
            row[name + "_ndcg10"] = ndcg
            row[name + "_mrr10"] = mrr
            row[name + "_judged10"] = sum(p in truth for p in pids[:10]) / max(len(pids[:10]), 1)
            row[name + "_ild10"] = compute_intra_list_diversity(pids[:10], engine.embeddings, engine.pid_to_idx)

        new_inputs = features(candidates)
        rel, ctr, cvr, fused = await score(rt.scorer, new_inputs)
        record("rrf", ids)
        record("dense", ranked(new_inputs[0][:, 1]))
        record("relevance", ranked(rel))
        if legacy:
            # Replay the old single-query serving features on exactly the same rows.
            old_budget = max(user["avg_price"] * 1.25, 1.0)
            omitted = [dict(c, bm25_score=c["bm25_score"] if "bm25" in c["sources"] else 0.0)
                       for c in candidates]
            for name, inputs in (("before", features(omitted, old_budget)),
                                 ("bm25_fixed", features(candidates, old_budget)),
                                 ("features_fixed", new_inputs)):
                *_, old_fused = await score(legacy, inputs)
                record(name, ranked(old_fused))

        scored = [dict(c, relevance_score=float(r), pctr=float(p), pcvr=float(v), final_score=float(f))
                  for c, r, p, v, f in zip(candidates, rel, ctr, cvr, fused)]
        # Auction and MMR are independent switches. Never mutate ad budgets during evaluation.
        for name, auction, mmr in (("after", False, False), ("ads", True, False),
                                  ("mmr", False, True), ("ads_mmr", True, True)):
            page = blend_organic_and_ads(
                scored, engine.embeddings, engine.pid_to_idx, top_k=10, enable_ads=auction,
                enable_mmr=mmr, max_ads_per_page=ads.max_ads_per_page, min_ad_spacing=ads.min_ad_spacing,
                min_ad_relevance=ads.min_ad_relevance, ecpm_alpha=ads.ecpm_alpha,
                mmr_lambda=cfg.mmr_lambda, brand_window_size=cfg.brand_window_size)
            record(name, [c["product_id"] for c in page])
            if auction:
                row[name + "_simulated_ecpm"] = sum(c["ecpm"] for c in page if c["is_ad_served"])
        rows.append(row)
        if len(rows) % 100 == 0:
            print(f"evaluated {len(rows)} queries", flush=True)
    return click_metrics(pd.concat(labels))


async def run_ablation(data_dir: Path | None = None, max_test_queries: int | None = None,
                       old_models: Path | None = None, details: Path | None = None) -> dict[str, Any]:
    base = data_dir or PROJECT_ROOT / "data"
    src = base / "processed"
    test = pd.read_parquet(src / "examples_test.parquet")
    if max_test_queries is not None:
        ids = test.query_id.drop_duplicates().sort_values()
        test = test[test.query_id.isin(ids.sample(min(len(ids), max_test_queries), random_state=42))]
    if test.empty:
        raise ValueError("Need at least one query")
    rt = create_runtime()
    if rt.settings.cache.redis_url:
        raise ValueError("Offline evaluation requires an isolated in-memory feature store")
    await rt.startup(data_dir=base)
    rows = []
    try:
        clicks = await evaluate(rt, test, old_models, rows)
    finally:
        await rt.shutdown()
    data = pd.DataFrame(rows)
    if details:
        details.parent.mkdir(parents=True, exist_ok=True)
        data.to_json(details, orient="records", lines=True, double_precision=12)
    measures = data.filter(regex=r"_(ndcg10|mrr10|judged10|ild10|simulated_ecpm|recall50)$")
    pairs = [("after", "rrf"), ("after", "dense"), ("mmr", "after"), ("ads", "after")]
    if old_models:
        pairs.extend([("bm25_fixed", "before"), ("features_fixed", "bm25_fixed"),
                      ("after", "features_fixed"), ("after", "before")])
    return {
        "protocol": "v2. gains 7/3/1/0; unknown=0; E/S recall; fixed post-filter organic pool; "
                    "ads auction within pool; paired query bootstrap 5000 seed 42",
        "dataset_meta": json.loads((src / "dataset_meta.json").read_text(encoding="utf-8")),
        "evaluated_queries": len(data), "candidates": int(data.pool_size.sum()),
        "bm25_recovered": int(data.bm25_recovered.sum()), "means": measures.mean().to_dict(),
        "slices": measures.filter(like="_ndcg10").groupby(data["slice"]).mean().to_dict("index"),
        "paired_ndcg10": {f"{a} - {b}": paired((data[a+"_ndcg10"] - data[b+"_ndcg10"]).to_numpy())
                          for a, b in pairs},
        "clicks": clicks, "offline_recall_p95_ms": float(data.recall_ms.quantile(.95)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--old-models", type=Path)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "eval/reports/ablation_latest.json")
    args = parser.parse_args()
    result = asyncio.run(run_ablation(args.data_dir, args.max_queries, args.old_models,
                                       args.output.with_suffix(".jsonl")))
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
