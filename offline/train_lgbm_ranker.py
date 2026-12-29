"""Train LightGBM LambdaRank Relevance Model and Export to ONNX Runtime."""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import onnxruntime as ort
import onnxmltools
import pandas as pd
from onnxmltools.convert.common.data_types import FloatTensorType
from sklearn.metrics import ndcg_score

from omnirec.engine.encoder import CompactTextEncoder, load_encoder  # noqa: F401
from offline.feature_engineering import (
    FeatureSpec,
    extract_dense_feature_dict,
    tokenize,
    vectorize_feature_dicts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def validation_mask(train: pd.DataFrame, seed: int = 42) -> np.ndarray:
    """Select whole queries for early stopping, independent of input row order."""
    ids = np.unique(train["query_id"])
    if len(ids) < 2:
        raise ValueError("LambdaRank requires at least two training queries")
    chosen = np.random.default_rng(seed).choice(ids, size=max(1, len(ids) // 5), replace=False)
    return train["query_id"].isin(chosen).to_numpy()


def build_feature_matrix(
    examples_df: pd.DataFrame,
    products_map: dict[str, dict[str, Any]],
    users_map: dict[str, dict[str, Any]],
    bm25_bundle: dict[str, Any],
    encoder: CompactTextEncoder,
    embeddings: np.ndarray,
    pid_to_idx: dict[str, int],
    spec: FeatureSpec,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build unified dense features + sequence embeddings for offline training."""
    bm25 = bm25_bundle["bm25"]
    unique_queries = examples_df["query"].unique().tolist()
    q_embs = encoder.encode(unique_queries)
    q_emb_map = {q: q_embs[i] for i, q in enumerate(unique_queries)}
    # Only score the judged pairs, without a queries x catalog allocation.
    bm25_scores = np.zeros(len(examples_df), dtype=np.float64)
    for q, rows in examples_df.groupby("query", sort=False).indices.items():
        doc_ids = [pid_to_idx[str(pid)] for pid in examples_df["product_id"].iloc[rows]]
        bm25_scores[rows] = bm25.get_batch_scores(tokenize(q), doc_ids)

    feat_dicts: list[dict[str, float]] = []
    emb_dim = int(embeddings.shape[1])
    cand_embs = np.zeros((len(examples_df), emb_dim), dtype=np.float32)
    hist_embs = np.zeros((len(examples_df), spec.history_len, emb_dim), dtype=np.float32)
    hist_masks = np.zeros((len(examples_df), spec.history_len), dtype=np.float32)

    for row_i, row in enumerate(examples_df.itertuples(index=False)):
        pid = str(row.product_id)
        uid = str(row.user_id)
        query = str(row.query)
        prod = products_map.get(pid, {})
        user = users_map.get(uid, {"recent_item_ids": [], "cat_affinity": {}, "brand_affinity": {}, "avg_price": 60.0})

        p_idx = pid_to_idx.get(pid)
        bm25_s = float(bm25_scores[row_i])
        p_vec = embeddings[p_idx] if p_idx is not None else np.zeros(emb_dim, dtype=np.float32)
        dense_cos = float(np.dot(q_emb_map[query], p_vec))
        cand_embs[row_i] = p_vec

        recent = [str(r) for r in user.get("recent_item_ids", [])][: spec.history_len]
        valid_vecs: list[np.ndarray] = []
        for h_i, r_pid in enumerate(recent):
            r_idx = pid_to_idx.get(r_pid)
            if r_idx is not None:
                hist_embs[row_i, h_i] = embeddings[r_idx]
                hist_masks[row_i, h_i] = 1.0
                if len(valid_vecs) < 3:
                    valid_vecs.append(embeddings[r_idx])
        seq_last3 = float(np.mean([np.dot(p_vec, v) for v in valid_vecs])) if valid_vecs else 0.0

        fd = extract_dense_feature_dict(
            query=query,
            product=prod,
            user_profile=user,
            bm25_score=bm25_s,
            dense_cosine=dense_cos,
            budget_max=float(getattr(row, "budget_max", 0.0) or 0.0) or None,
            seq_last3_cosine=seq_last3,
            agent_preferences=None,
        )
        feat_dicts.append(fd)

    X = vectorize_feature_dicts(spec, feat_dicts)
    return X, cand_embs, hist_embs, hist_masks


def _group_ndcg(df: pd.DataFrame, scores: np.ndarray, k: int = 10) -> float:
    tmp = df[["query_id", "esci_gain"]].copy()
    tmp["score"] = scores
    ndcgs: list[float] = []
    for _, grp in tmp.groupby("query_id"):
        if len(grp) < 2 or grp["esci_gain"].max() <= 0:
            continue
        ndcgs.append(float(ndcg_score([2 ** grp["esci_gain"].to_numpy() - 1], [grp["score"].to_numpy()], k=k)))
    return float(np.mean(ndcgs)) if ndcgs else 0.0


def train_and_export_lgbm(data_dir: Path | None = None) -> dict[str, Any]:
    base = data_dir or (PROJECT_ROOT / "data")
    processed = base / "processed"
    idx_dir = base / "indices"
    model_dir = base / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    spec = FeatureSpec(PROJECT_ROOT / "configs" / "feature_spec.yaml")
    products_df = pd.read_parquet(processed / "products.parquet")
    users_df = pd.read_parquet(processed / "users.parquet")
    train_df = pd.read_parquet(processed / "examples_train.parquet").sort_values("query_id").reset_index(drop=True)
    test_df = pd.read_parquet(processed / "examples_test.parquet").sort_values("query_id").reset_index(drop=True)

    products_map = products_df.set_index("product_id").to_dict("index")
    users_map = users_df.set_index("user_id").to_dict("index")
    with (idx_dir / "bm25_index.pkl").open("rb") as f:
        bm25_bundle = pickle.load(f)
    encoder = load_encoder(idx_dir)
    embeddings = np.load(idx_dir / "product_embeddings.npy")
    with (idx_dir / "product_id_order.json").open("r", encoding="utf-8") as f:
        pid_order = json.load(f)
    pid_to_idx = {pid: i for i, pid in enumerate(pid_order)}

    X_train, _, _, _ = build_feature_matrix(train_df, products_map, users_map, bm25_bundle, encoder, embeddings, pid_to_idx, spec)

    y_train = train_df["esci_gain"].to_numpy(dtype=np.int32)
    is_dev = validation_mask(train_df)
    if set(train_df.query_id) & set(test_df.query_id):
        raise ValueError("Query ID leakage between train and test")
    fit_groups = train_df[~is_dev].groupby("query_id").size().to_numpy()
    dev_groups = train_df[is_dev].groupby("query_id").size().to_numpy()
    train_groups = train_df.groupby("query_id", sort=True).size().to_numpy()

    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=6,
        min_child_samples=40,
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample_for_bin=50000,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=42,
        verbose=-1,
    )
    ranker.fit(
        X_train[~is_dev], y_train[~is_dev], group=fit_groups,
        eval_set=[(X_train[is_dev], y_train[is_dev])], eval_group=[dev_groups],
        eval_at=[10], callbacks=[lgb.early_stopping(35, verbose=False)],
    )
    best_iteration = ranker.best_iteration_ or ranker.n_estimators
    # Freeze the iteration count, then fit all training queries before final evaluation.
    ranker.set_params(n_estimators=best_iteration)
    ranker.fit(X_train, y_train, group=train_groups, eval_at=[10])
    split = {"fit": train_df.loc[~is_dev, "query_id"].unique().tolist(),
             "dev": train_df.loc[is_dev, "query_id"].unique().tolist(),
             "test": test_df.query_id.unique().tolist()}
    (model_dir / "splits.json").write_text(json.dumps(split), encoding="utf-8")

    X_test, _, _, _ = build_feature_matrix(test_df, products_map, users_map, bm25_bundle, encoder, embeddings, pid_to_idx, spec)
    native_preds = ranker.predict(X_test).astype(np.float32)
    native_ndcg10 = _group_ndcg(test_df, native_preds, k=10)
    bm25_ndcg10 = _group_ndcg(test_df, X_test[:, 0], k=10)
    dense_ndcg10 = _group_ndcg(test_df, X_test[:, 1], k=10)

    # Export to ONNX (byte-stream I/O supports Unicode Windows paths cleanly)
    onnx_path = model_dir / "lgbm_ranker.onnx"
    initial_types = [("dense_input", FloatTensorType([None, spec.num_dense_features]))]
    onnx_model = onnxmltools.convert_lightgbm(ranker.booster_, initial_types=initial_types, target_opset=15)
    onnx_bytes = onnx_model.SerializeToString()
    onnx_path.write_bytes(onnx_bytes)

    # Parity & latency check via ONNX Runtime
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_preds = sess.run(None, {in_name: X_test})[0].reshape(-1).astype(np.float32)
    max_abs_diff = float(np.max(np.abs(native_preds - ort_preds)))

    # Benchmark batch-100 inference latency
    batch_100 = X_test[: min(100, len(X_test))]
    for _ in range(10):
        sess.run(None, {in_name: batch_100})
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        sess.run(None, {in_name: batch_100})
    avg_batch100_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    metrics = {
        "model": "LightGBM-LambdaRank-ONNX",
        "feature_spec_version": spec.version,
        "encoder_type": getattr(encoder, "encoder_type", "svd"),
        "embedding_dim": int(embeddings.shape[1]),
        "num_features": spec.num_dense_features,
        "best_iteration": int(best_iteration),
        "ndcg_protocol": "judged pairs only, gains 7/3/1/0, average ties, k=10",
        "validation": "20% training query IDs, seed 42, refit all train",
        "queries": {name: len(ids) for name, ids in split.items()},
        "test_bm25_ndcg_at_10": round(bm25_ndcg10, 5),
        "test_dense_ndcg_at_10": round(dense_ndcg10, 5),
        "test_lgbm_ndcg_at_10": round(native_ndcg10, 5),
        "ndcg10_lift_over_bm25": round(native_ndcg10 - bm25_ndcg10, 5),
        "onnx_max_abs_diff": max_abs_diff,
        "onnx_batch100_avg_ms": round(avg_batch100_ms, 4),
    }
    with (model_dir / "lgbm_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LightGBM LambdaRank and export ONNX.")
    parser.add_argument("--data-dir", type=str, default=None)
    args = parser.parse_args()
    metrics = train_and_export_lgbm(Path(args.data_dir) if args.data_dir else None)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
