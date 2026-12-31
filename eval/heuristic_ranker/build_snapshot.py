"""Freeze fixed post-filter candidate pools for fit / dev / test splits.

Pre-computes parallel_recall + apply_hard_filters + dense_x + ONNX baseline scores once,
enabling sub-second heuristic ranker evaluation during the evolution loop.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from omnirec.app_state import create_runtime
from omnirec.engine.filters import apply_hard_filters
from omnirec.schemas.models import HardFilters

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_split_ids(data_dir: Path, splits_path: Path | None) -> dict[str, set[int]]:
    if splits_path is not None and not splits_path.is_file():
        raise FileNotFoundError(splits_path)
    candidates = [
        splits_path,
        data_dir / "models" / "splits.json",
        PROJECT_ROOT / "eval" / "reports" / "week1" / "splits.json",
    ]
    for p in candidates:
        if p is not None and p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            return {k: {int(x) for x in v} for k, v in raw.items()}
    return {}


async def _snapshot_frame(
    rt: Any,
    df: pd.DataFrame,
    split_name: str,
    max_queries: int | None = None,
) -> list[dict[str, Any]]:
    engine, cfg, ads = rt.recall_engine, rt.settings.ranking, rt.settings.ads
    qids = sorted(df["query_id"].unique().tolist())
    if max_queries is not None and len(qids) > max_queries:
        rng = np.random.default_rng(42)
        qids = sorted(rng.choice(qids, size=max_queries, replace=False).tolist())
        df = df[df["query_id"].isin(qids)]

    records: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for idx, (qid, group) in enumerate(df.groupby("query_id", sort=True), start=1):
        q = str(group["query"].iloc[0])
        uid = str(group["user_id"].iloc[0])
        q_slice = str(group["query_complexity"].iloc[0]) if "query_complexity" in group.columns else "unknown"
        truth = dict(zip(group["product_id"].astype(str), group["esci_gain"].astype(int).tolist()))

        profile = await rt.feature_store.get_user_profile(uid)
        user = profile.to_feature_dict()

        found, reasons = await engine.parallel_recall(
            [q],
            profile.recent_item_ids,
            [],
            cfg.recall_top_k_per_channel,
            False,
            timeout_ms=30000,
        )
        if reasons:
            raise RuntimeError(f"Recall degraded on qid={qid}: {reasons}")

        candidates = [
            {
                "product_id": c.product_id,
                "product": rt.products_map[c.product_id],
                "bm25_score": float(c.bm25_score),
                "dense_score": float(c.dense_score),
                "i2i_score": float(c.i2i_score),
                "rrf_score": float(c.rrf_score),
                "recall_sources": list(c.sources),
            }
            for c in found[: 2 * cfg.max_candidates_to_rank]
            if c.product_id in rt.products_map
        ]
        candidates = apply_hard_filters(
            candidates,
            HardFilters(),
            profile,
            rt.feature_store,
            ads.freq_cap_per_user,
        )[: cfg.max_candidates_to_rank]

        if not candidates:
            continue

        dense_x, cand_emb, hist_emb, hist_mask = rt.feature_extractor.build_batch(
            query=q,
            candidates=candidates,
            user_profile=user,
            embeddings=engine.embeddings,
            pid_to_idx=engine.pid_to_idx,
            budget_max=None,
        )
        rel, pctr, pcvr, fused, lite, reason = await rt.scorer.score_batch(
            dense_x, cand_emb, hist_emb, hist_mask, timeout_ms=30000
        )
        if lite:
            raise RuntimeError(f"ONNX fallback triggered during snapshot on qid={qid}: {reason}")
        lite_rel, _, _, lite_fused = rt.scorer.score_lite_fallback(dense_x)

        compact_cands = []
        for c in candidates:
            p = c["product"]
            compact_cands.append(
                {
                    "product_id": str(c["product_id"]),
                    "title": str(p.get("title", "") or ""),
                    "brand": str(p.get("brand", "generic") or "generic"),
                    "category": str(p.get("category", "general") or "general"),
                    "color": str(p.get("color", "unknown") or "unknown"),
                    "price": float(p.get("price", 0.0) or 0.0),
                    "rating": float(p.get("rating", 0.0) or 0.0),
                    "review_count": int(p.get("review_count", 0) or 0),
                    "bm25_score": float(c["bm25_score"]),
                    "dense_score": float(c["dense_score"]),
                    "rrf_score": float(c["rrf_score"]),
                    "recall_sources": list(c["recall_sources"]),
                }
            )

        records.append(
            {
                "query_id": int(qid),
                "query": q,
                "slice": q_slice,
                "truth": truth,
                "product_ids": [c["product_id"] for c in compact_cands],
                "dense_x": dense_x.astype(np.float32),
                "candidates": compact_cands,
                "baselines": {
                    "rrf": np.array([c["rrf_score"] for c in compact_cands], dtype=np.float32),
                    "dense": dense_x[:, 1].astype(np.float32),
                    "l2_v0_rel": lite_rel.astype(np.float32),
                    "l2_v0_fused": lite_fused.astype(np.float32),
                    "onnx_rel": rel.astype(np.float32),
                    "onnx_full": fused.astype(np.float32),
                    "pctr": pctr.astype(np.float32),
                    "pcvr": pcvr.astype(np.float32),
                },
            }
        )
        if idx % 100 == 0 or idx == len(qids):
            elapsed = time.perf_counter() - t0
            print(f"[{split_name}] snapshotted {idx}/{len(qids)} queries ({elapsed:.1f}s)", flush=True)

    return records


async def build_snapshots(
    data_dir: Path,
    out_dir: Path,
    splits_path: Path | None,
    requested_splits: list[str],
    max_fit_queries: int | None,
) -> None:
    processed = data_dir / "processed"
    train_df = pd.read_parquet(processed / "examples_train.parquet")
    test_df = pd.read_parquet(processed / "examples_test.parquet")

    if set(train_df["query_id"]) & set(test_df["query_id"]):
        raise ValueError("Query ID leakage detected between train and test!")

    split_ids = _load_split_ids(data_dir, splits_path)
    if split_ids and {"fit", "dev"}.intersection(requested_splits):
        fit, dev = split_ids.get("fit", set()), split_ids.get("dev", set())
        if not fit or not dev or fit & dev or fit | dev != set(train_df["query_id"]):
            raise ValueError("Expected complete, disjoint fit/dev query IDs for this dataset")
    if "fit" in split_ids and "dev" in split_ids:
        fit_df = train_df[train_df["query_id"].isin(split_ids["fit"])]
        dev_df = train_df[train_df["query_id"].isin(split_ids["dev"])]
    else:
        qids = np.sort(train_df["query_id"].unique())
        dev_ids = set(np.random.default_rng(42).choice(qids, size=max(1, len(qids) // 5), replace=False).tolist())
        dev_df = train_df[train_df["query_id"].isin(dev_ids)]
        fit_df = train_df[~train_df["query_id"].isin(dev_ids)]

    frames = {"fit": fit_df, "dev": dev_df, "test": test_df}
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = create_runtime()
    if rt.settings.cache.redis_url:
        raise ValueError("Snapshot generation requires isolated in-memory feature store (OMNIREC_REDIS_URL='')")
    await rt.startup(data_dir=data_dir)
    try:
        meta: dict[str, Any] = {"data_dir": str(data_dir), "splits": {}}
        for name in requested_splits:
            limit = max_fit_queries if name == "fit" else None
            recs = await _snapshot_frame(rt, frames[name], name, max_queries=limit)
            target = out_dir / f"{name}.pkl"
            with target.open("wb") as f:
                pickle.dump(recs, f, protocol=pickle.HIGHEST_PROTOCOL)
            meta["splits"][name] = {
                "queries": len(recs),
                "candidates": sum(len(r["product_ids"]) for r in recs),
                "file": str(target),
            }
        (out_dir / "snapshot_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(json.dumps(meta, indent=2))
    finally:
        await rt.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "week1")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--splits-json", type=Path, default=None)
    parser.add_argument("--splits", nargs="+", default=["fit", "dev", "test"], choices=["fit", "dev", "test"])
    parser.add_argument("--max-fit-queries", type=int, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or (args.data_dir / "hl_snapshots")
    asyncio.run(build_snapshots(args.data_dir, out_dir, args.splits_json, args.splits, args.max_fit_queries))


if __name__ == "__main__":
    main()
