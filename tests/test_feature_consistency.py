"""Verify zero training-serving skew between offline FG extraction and online feature extractor."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from offline.feature_engineering import FeatureSpec
from offline.train_lgbm_ranker import build_feature_matrix
from omnirec.engine.encoder import load_encoder
from omnirec.feature_store.feature_extractor import OnlineFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_offline_online_feature_parity(test_data_dir: Path) -> None:
    spec_path = PROJECT_ROOT / "configs" / "feature_spec.yaml"
    spec = FeatureSpec(spec_path)
    extractor = OnlineFeatureExtractor(spec_path)

    products_df = pd.read_parquet(test_data_dir / "processed" / "products.parquet")
    users_df = pd.read_parquet(test_data_dir / "processed" / "users.parquet")
    test_df = pd.read_parquet(test_data_dir / "processed" / "examples_test.parquet").head(12).reset_index(drop=True)

    products_map = products_df.set_index("product_id").to_dict("index")
    users_map = users_df.set_index("user_id").to_dict("index")
    with (test_data_dir / "indices" / "bm25_index.pkl").open("rb") as f:
        bm25_bundle = pickle.load(f)
    encoder = load_encoder(test_data_dir / "indices")
    embeddings = np.load(test_data_dir / "indices" / "product_embeddings.npy")
    pid_order = json.loads((test_data_dir / "indices" / "product_id_order.json").read_text(encoding="utf-8"))
    pid_to_idx = {pid: i for i, pid in enumerate(pid_order)}

    X_off, c_off, h_off, m_off = build_feature_matrix(
        test_df, products_map, users_map, bm25_bundle, encoder, embeddings, pid_to_idx, spec
    )

    from offline.feature_engineering import tokenize

    bm25 = bm25_bundle["bm25"]
    for i, row in enumerate(test_df.itertuples(index=False)):
        pid = str(row.product_id)
        q = str(row.query)
        uid = str(row.user_id)
        p_idx = pid_to_idx[pid]
        bm25_s = float(bm25.get_scores(tokenize(q))[p_idx])
        q_vec = encoder.encode([q])[0]
        dense_s = float(np.dot(q_vec, embeddings[p_idx]))

        cand = [{"product_id": pid, "product": products_map[pid], "bm25_score": bm25_s, "dense_score": dense_s}]
        X_on, c_on, h_on, m_on = extractor.build_batch(
            query=q,
            candidates=cand,
            user_profile=users_map[uid],
            embeddings=embeddings,
            pid_to_idx=pid_to_idx,
            budget_max=float(row.budget_max),
        )
        assert np.max(np.abs(X_off[i] - X_on[0])) < 1e-6
        assert np.max(np.abs(c_off[i] - c_on[0])) < 1e-6
        assert np.max(np.abs(h_off[i] - h_on[0])) < 1e-6
        assert np.max(np.abs(m_off[i] - m_on[0])) < 1e-6
