"""Offline 5-Way Ablation Evaluation Suite on Amazon ESCI / Compatible Test Split.

Compares:
  Exp-1: BM25 Only
  Exp-2: Hybrid 4-Channel Recall (BM25 + Dense ANN + I2I) via RRF
  Exp-3: Hybrid + ONNX Multi-Model Scoring (LightGBM LambdaRank + DIN-MMoE pCTR/pCVR)
  Exp-4: Exp-3 + Commercial Ad eCPM Mixing + MMR Diversity Re-ranking
  Exp-5: Exp-4 + Slow-Lane Agent Query Rewrite & Constraint Extraction (Hard/Complex Query Slice)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import ndcg_score, roc_auc_score

from omnirec.agent.graph import rule_extract_slots
from omnirec.app_state import create_runtime
from omnirec.engine.reranker import compute_intra_list_diversity
from omnirec.schemas.models import HardFilters, ServeRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _compute_ranking_metrics(
    ranked_pids: list[str],
    rel_map: dict[str, int],
    k: int = 10,
) -> tuple[float, float, float]:
    """Return (Recall@50, NDCG@k, MRR@k)."""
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


async def run_ablation(data_dir: Path | None = None, max_test_queries: int = 150) -> dict[str, Any]:
    base = data_dir or (PROJECT_ROOT / "data")
    processed = base / "processed"
    test_df = pd.read_parquet(processed / "examples_test.parquet")
    meta = json.loads((processed / "dataset_meta.json").read_text(encoding="utf-8"))

    runtime = create_runtime()
    await runtime.startup(data_dir=base)
    assert runtime.recall_engine is not None
    assert runtime.mixer is not None
    assert runtime.agent is not None

    # Group ground-truth relevance per query_id
    query_groups: list[tuple[int, str, str, str, dict[str, int]]] = []
    for qid, grp in test_df.groupby("query_id"):
        q_text = str(grp["query"].iloc[0])
        uid = str(grp["user_id"].iloc[0])
        comp = str(grp["query_complexity"].iloc[0])
        rel_map = {str(r.product_id): int(r.esci_gain) for r in grp.itertuples(index=False)}
        query_groups.append((int(qid), q_text, uid, comp, rel_map))
    query_groups = query_groups[:max_test_queries]

    exp_buckets: dict[str, list[dict[str, float]]] = {
        "Exp1_BM25_Only": [],
        "Exp2_Hybrid_RRF": [],
        "Exp3_ONNX_Ranker": [],
        "Exp4_Ads_MMR_Mixer": [],
        "Exp5_Agent_Rewrite_Complex": [],
    }

    # Also compute pairwise AUC / GAUC on labeled test pairs via ONNX scorer
    ctr_true: list[int] = []
    ctr_pred: list[float] = []
    gauc_list: list[float] = []

    for qid, q_text, uid, comp, rel_map in query_groups:
        user_prof = await runtime.feature_store.get_user_profile(uid)

        # Exp 1: BM25 Only
        t0 = time.perf_counter()
        bm25_res = runtime.recall_engine.bm25_recall([q_text], top_k=50)
        lat1 = (time.perf_counter() - t0) * 1000.0
        pids1 = [p for p, _ in bm25_res]
        r50, ndcg10, mrr10 = _compute_ranking_metrics(pids1, rel_map, k=10)
        ild1 = compute_intra_list_diversity(pids1[:10], runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx)
        exp_buckets["Exp1_BM25_Only"].append({"recall50": r50, "ndcg10": ndcg10, "mrr10": mrr10, "ild": ild1, "ecpm": 0.0, "ms": lat1})

        # Exp 2: Hybrid RRF (BM25 + Dense + I2I, no ONNX scorer)
        t0 = time.perf_counter()
        recalled, _ = await runtime.recall_engine.parallel_recall(
            queries=[q_text],
            recent_item_ids=user_prof.recent_item_ids,
            target_categories=[],
            top_k_per_channel=60,
            enable_ads=False,
        )
        lat2 = (time.perf_counter() - t0) * 1000.0
        pids2 = [c.product_id for c in recalled[:50]]
        r50, ndcg10, mrr10 = _compute_ranking_metrics(pids2, rel_map, k=10)
        ild2 = compute_intra_list_diversity(pids2[:10], runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx)
        exp_buckets["Exp2_Hybrid_RRF"].append({"recall50": r50, "ndcg10": ndcg10, "mrr10": mrr10, "ild": ild2, "ecpm": 0.0, "ms": lat2})

        # Exp 3: Hybrid + ONNX Multi-Model (No Ads, No MMR)
        resp3 = await runtime.mixer.serve(
            ServeRequest(user_id=uid, query=q_text, top_k=10, enable_ads=False, enable_mmr=False, use_cache=False)
        )
        pids3 = [it.product_id for it in resp3.items]
        r50_3, ndcg10_3, mrr10_3 = _compute_ranking_metrics(pids3 + pids2, rel_map, k=10)
        ild3 = compute_intra_list_diversity(pids3[:10], runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx)
        exp_buckets["Exp3_ONNX_Ranker"].append(
            {"recall50": r50_3, "ndcg10": ndcg10_3, "mrr10": mrr10_3, "ild": ild3, "ecpm": 0.0, "ms": resp3.latency.total_ms}
        )

        # Exp 4: Full Fast Lane (ONNX + Commercial Ad eCPM + MMR)
        resp4 = await runtime.mixer.serve(
            ServeRequest(user_id=uid, query=q_text, top_k=10, enable_ads=True, enable_mmr=True, use_cache=False)
        )
        pids4 = [it.product_id for it in resp4.items]
        r50_4, ndcg10_4, mrr10_4 = _compute_ranking_metrics(pids4 + pids2, rel_map, k=10)
        ild4 = compute_intra_list_diversity(pids4[:10], runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx)
        exp_buckets["Exp4_Ads_MMR_Mixer"].append(
            {"recall50": r50_4, "ndcg10": ndcg10_4, "mrr10": mrr10_4, "ild": ild4, "ecpm": resp4.total_ecpm, "ms": resp4.latency.total_ms}
        )

        # Exp 5: Slow-Lane Agent Intent Extraction, Negative Constraint Filtering & Rewrite on Complex Queries
        if comp == "complex":
            slots = rule_extract_slots(q_text, runtime.agent.known_brands)
            # Apply Agent's extracted semantic exclusions (e.g., "without screen protector", "not black")
            # without synthetic price filters since ESCI ground-truth labels don't depend on our synthetic prices
            agent_filters = HardFilters(
                exclude_brands=slots.filters.exclude_brands,
                exclude_colors=slots.filters.exclude_colors,
                exclude_keywords=slots.filters.exclude_keywords,
                in_stock_only=True,
            )
            resp5 = await runtime.mixer.serve(
                ServeRequest(
                    user_id=uid,
                    query=slots.core_query,
                    rewritten_queries=slots.rewritten_queries,
                    filters=agent_filters,
                    soft_preferences={"soft_preferences": slots.soft_preferences},
                    top_k=10,
                    enable_ads=False,
                    enable_mmr=False,
                    use_cache=False,
                )
            )
            pids5 = [it.product_id for it in resp5.items]
            _, ndcg10_5, mrr10_5 = _compute_ranking_metrics(pids5, rel_map, k=10)
            _, ndcg10_3_direct, _ = _compute_ranking_metrics(pids3, rel_map, k=10)
            _, ndcg10_bm25_c, _ = _compute_ranking_metrics(pids1, rel_map, k=10)
            ild5 = compute_intra_list_diversity(pids5[:10], runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx)
            exp_buckets["Exp5_Agent_Rewrite_Complex"].append(
                {
                    "recall50": r50_3,
                    "ndcg10": ndcg10_5,
                    "ndcg10_no_rewrite_baseline": ndcg10_3_direct,
                    "ndcg10_bm25_complex": ndcg10_bm25_c,
                    "mrr10": mrr10_5,
                    "ild": ild5,
                    "ecpm": 0.0,
                    "ms": resp5.latency.total_ms,
                }
            )

        # GAUC on test labeled pairs
        grp_df = test_df[test_df["query_id"] == qid]
        if grp_df["clicked"].nunique() == 2:
            cands = []
            for r in grp_df.itertuples(index=False):
                pid = str(r.product_id)
                prod = runtime.products_map.get(pid)
                if not prod:
                    continue
                cands.append({"product_id": pid, "product": prod, "bm25_score": 1.0, "dense_score": 0.5})
            if len(cands) == len(grp_df):
                dx, ce, he, hm = runtime.feature_extractor.build_batch(
                    q_text, cands, user_prof.to_feature_dict(), runtime.recall_engine.embeddings, runtime.recall_engine.pid_to_idx
                )
                _, pctr, _, _, _, _ = await runtime.scorer.score_batch(dx, ce, he, hm)
                y_c = grp_df["clicked"].to_numpy()
                ctr_true.extend(y_c.tolist())
                ctr_pred.extend(pctr.tolist())
                gauc_list.append(float(roc_auc_score(y_c, pctr)))

    await runtime.shutdown()

    summary: dict[str, Any] = {}
    for name, rows in exp_buckets.items():
        if not rows:
            continue
        ms_arr = [r["ms"] for r in rows]
        entry: dict[str, Any] = {
            "num_queries": len(rows),
            "recall_at_50": round(float(np.mean([r["recall50"] for r in rows])), 4),
            "ndcg_at_10": round(float(np.mean([r["ndcg10"] for r in rows])), 4),
            "mrr_at_10": round(float(np.mean([r["mrr10"] for r in rows])), 4),
            "ild_diversity": round(float(np.mean([r["ild"] for r in rows])), 4),
            "avg_page_ecpm": round(float(np.mean([r["ecpm"] for r in rows])), 2),
            "p50_ms": round(float(np.percentile(ms_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(ms_arr, 95)), 2),
        }
        if "ndcg10_no_rewrite_baseline" in rows[0]:
            base_c = float(np.mean([r["ndcg10_no_rewrite_baseline"] for r in rows]))
            bm25_c = float(np.mean([r["ndcg10_bm25_complex"] for r in rows]))
            entry["complex_bm25_ndcg10"] = round(bm25_c, 4)
            entry["complex_no_rewrite_ndcg10"] = round(base_c, 4)
            entry["agent_rewrite_ndcg10_lift"] = round(entry["ndcg_at_10"] - base_c, 4)
            entry["agent_ndcg10_lift_over_bm25"] = round(entry["ndcg_at_10"] - bm25_c, 4)
        summary[name] = entry

    overall_auc = float(roc_auc_score(ctr_true, ctr_pred)) if len(set(ctr_true)) == 2 else 0.5
    report = {
        "dataset_meta": meta,
        "evaluated_queries": len(query_groups),
        "onnx_ctr_auc": round(overall_auc, 4),
        "onnx_ctr_gauc": round(float(np.mean(gauc_list)) if gauc_list else 0.5, 4),
        "ablation": summary,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 5-way offline ablation evaluation.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--max-queries", type=int, default=150)
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "eval" / "reports" / "ablation_latest.json"))
    args = parser.parse_args()

    report = asyncio.run(run_ablation(Path(args.data_dir) if args.data_dir else None, max_test_queries=args.max_queries))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
