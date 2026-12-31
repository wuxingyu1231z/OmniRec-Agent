"""Sub-second evaluator for Heuristic Ranker vs RRF / L2 v0 / ONNX Full / ONNX Relevance."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.heuristic_ranker.gate import DEFAULT_TARGET, load_ranker_module


def _ndcg_mrr(ranked_pids: list[str], truth: dict[str, int], k: int = 10) -> tuple[float, float, float]:
    """Protocol v2 full-catalog NDCG@k (gains 7/3/1/0, unjudged=0), MRR@k, Judged@k."""
    ideal_gains = sorted(truth.values(), reverse=True)[:k]
    mrr = 0.0
    for r_i, pid in enumerate(ranked_pids[:k], start=1):
        if truth.get(pid, 0) >= 2:
            mrr = 1.0 / r_i
            break
    judged = sum(1 for pid in ranked_pids[:k] if pid in truth) / max(len(ranked_pids[:k]), 1)
    if not ideal_gains or max(ideal_gains) <= 0:
        return 0.0, mrr, judged
    dcg = sum((2 ** truth.get(pid, 0) - 1) / np.log2(r_i + 1) for r_i, pid in enumerate(ranked_pids[:k], start=1))
    idcg = sum((2**g - 1) / np.log2(r_i + 1) for r_i, g in enumerate(ideal_gains, start=1))
    return (float(dcg / idcg) if idcg > 0 else 0.0), mrr, judged


def _given_pool_ndcg(ranked_pids: list[str], truth: dict[str, int], k: int = 10) -> float:
    """Anti-reward-hacking metric: NDCG@k strictly over judged items present in the candidate pool."""
    judged_ranked = [pid for pid in ranked_pids if pid in truth]
    if not judged_ranked:
        return 0.0
    ideal_gains = sorted((truth[pid] for pid in judged_ranked), reverse=True)[:k]
    if not ideal_gains or max(ideal_gains) <= 0:
        return 0.0
    dcg = sum((2 ** truth[pid] - 1) / np.log2(r_i + 1) for r_i, pid in enumerate(judged_ranked[:k], start=1))
    idcg = sum((2**g - 1) / np.log2(r_i + 1) for r_i, g in enumerate(ideal_gains, start=1))
    return float(dcg / idcg) if idcg > 0 else 0.0


def paired_bootstrap(delta: np.ndarray, seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    draws = [rng.choice(delta, size=(100, len(delta))).mean(axis=1) for _ in range(50)]
    return {
        "delta": float(delta.mean()),
        "ci95": np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist(),
        "wins": int((delta > 1e-9).sum()),
        "losses": int((delta < -1e-9).sum()),
    }


def evaluate_snapshot(
    snapshot_path: Path,
    code_path: Path = DEFAULT_TARGET,
    details_out: Path | None = None,
) -> dict[str, Any]:
    with snapshot_path.open("rb") as f:
        records: list[dict[str, Any]] = pickle.load(f)

    mod = load_ranker_module(code_path)
    score_fn = mod.score_candidates

    rows: list[dict[str, Any]] = []
    hl_latencies_ms: list[float] = []

    for rec in records:
        pids: list[str] = rec["product_ids"]
        truth: dict[str, int] = rec["truth"]
        dense_x: np.ndarray = rec["dense_x"]
        cands: list[dict[str, Any]] = rec["candidates"]

        t0 = time.perf_counter()
        hl_scores = np.asarray(score_fn(rec["query"], dense_x, cands), dtype=np.float32).reshape(-1)
        hl_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        methods = {
            "rrf": rec["baselines"]["rrf"],
            "dense": rec["baselines"]["dense"],
            "l2_v0": rec["baselines"]["l2_v0_rel"],
            "onnx_full": rec["baselines"]["onnx_full"],
            "onnx_rel": rec["baselines"]["onnx_rel"],
            "hl": hl_scores,
        }

        row: dict[str, Any] = {
            "query_id": rec["query_id"],
            "query": rec["query"],
            "slice": rec["slice"],
            "pool_size": len(pids),
        }
        for name, sc in methods.items():
            order = np.argsort(-sc, kind="stable")
            ranked = [pids[i] for i in order]
            ndcg10, mrr10, judged10 = _ndcg_mrr(ranked, truth, k=10)
            gp_ndcg10 = _given_pool_ndcg(ranked, truth, k=10)
            row[f"{name}_ndcg10"] = ndcg10
            row[f"{name}_mrr10"] = mrr10
            row[f"{name}_judged10"] = judged10
            row[f"{name}_gp_ndcg10"] = gp_ndcg10
        rows.append(row)

    df = pd.DataFrame(rows)
    if details_out is not None:
        details_out.parent.mkdir(parents=True, exist_ok=True)
        df.to_json(details_out, orient="records", lines=True, double_precision=10)

    summary_methods = {}
    for name in ("rrf", "dense", "l2_v0", "onnx_full", "onnx_rel", "hl"):
        summary_methods[name] = {
            "ndcg10": float(df[f"{name}_ndcg10"].mean()),
            "gp_ndcg10": float(df[f"{name}_gp_ndcg10"].mean()),
            "mrr10": float(df[f"{name}_mrr10"].mean()),
            "judged10": float(df[f"{name}_judged10"].mean()),
            "slices_ndcg10": df.groupby("slice")[f"{name}_ndcg10"].mean().to_dict(),
        }

    comparisons = {}
    for base in ("rrf", "l2_v0", "onnx_full", "onnx_rel"):
        comparisons[f"hl - {base}"] = paired_bootstrap((df["hl_ndcg10"] - df[f"{base}_ndcg10"]).to_numpy())
        comparisons[f"hl_gp - {base}_gp"] = paired_bootstrap((df["hl_gp_ndcg10"] - df[f"{base}_gp_ndcg10"]).to_numpy())

    return {
        "snapshot": str(snapshot_path),
        "queries": len(df),
        "hl_latency_ms": {
            "avg": round(float(np.mean(hl_latencies_ms)), 4),
            "p95": round(float(np.percentile(hl_latencies_ms, 95)), 4),
        },
        "methods": summary_methods,
        "paired_bootstrap": comparisons,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=PROJECT_ROOT / "data" / "week1" / "hl_snapshots")
    parser.add_argument("--splits", nargs="+", default=["fit", "dev"], choices=["fit", "dev", "test"])
    parser.add_argument("--code", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    out = {}
    for sp in args.splits:
        snap = args.snapshot_dir / f"{sp}.pkl"
        if not snap.exists():
            raise FileNotFoundError(f"Missing snapshot {snap}. Run build_snapshot.py first.")
        details = args.output.with_name(f"{args.output.stem}_{sp}.jsonl") if args.output else None
        out[sp] = evaluate_snapshot(snap, code_path=args.code, details_out=details)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
