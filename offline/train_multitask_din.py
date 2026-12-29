"""Train PyTorch DIN + MMoE + ESMM Multi-Task (pCTR / pCVR) Model and Export to ONNX.

Highlights for industrial RecSys/Ads:
  - DIN Target Attention over user recent interaction sequence embeddings.
  - MMoE (Multi-gate Mixture-of-Experts) shared representation with task-specific gates.
  - ESMM (Entire Space Multi-Task Model) loss: trains pCTR on all impressions and
    pCTCVR = pCTR * pCVR on entire space to eliminate CVR Sample Selection Bias (SSB).
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from omnirec.engine.encoder import CompactTextEncoder, load_encoder  # noqa: F401
from offline.feature_engineering import FeatureSpec
from offline.train_lgbm_ranker import build_feature_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class DINAttention(nn.Module):
    """Deep Interest Network target-attention pooling over user behavior sequence."""

    def __init__(self, emb_dim: int = 64) -> None:
        super().__init__()
        self.att_mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, cand_emb: torch.Tensor, hist_emb: torch.Tensor, hist_mask: torch.Tensor) -> torch.Tensor:
        # cand_emb: [B, D], hist_emb: [B, L, D], hist_mask: [B, L]
        seq_len = hist_emb.size(1)
        cand_exp = cand_emb.unsqueeze(1).expand(-1, seq_len, -1)
        att_in = torch.cat([cand_exp, hist_emb, cand_exp - hist_emb, cand_exp * hist_emb], dim=-1)
        scores = self.att_mlp(att_in).squeeze(-1)  # [B, L]
        scores = scores.masked_fill(hist_mask <= 0.5, -1e9)
        weights = torch.softmax(scores, dim=-1) * hist_mask
        weight_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = weights / weight_sum
        pooled = torch.sum(hist_emb * weights.unsqueeze(-1), dim=1)  # [B, D]
        return pooled


class DINMMoERanker(nn.Module):
    """Joint pCTR / pCVR Multi-Task Ranker (DIN + MMoE + ESMM)."""

    def __init__(self, num_dense: int, emb_dim: int = 64, num_experts: int = 4, expert_dim: int = 64) -> None:
        super().__init__()
        self.din = DINAttention(emb_dim=emb_dim)
        in_dim = num_dense + emb_dim * 2
        self.input_norm = nn.LayerNorm(in_dim)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, expert_dim),
                    nn.ReLU(),
                    nn.Dropout(0.1),
                    nn.Linear(expert_dim, expert_dim),
                    nn.ReLU(),
                )
                for _ in range(num_experts)
            ]
        )
        self.gate_ctr = nn.Linear(in_dim, num_experts)
        self.gate_cvr = nn.Linear(in_dim, num_experts)

        self.tower_ctr = nn.Sequential(nn.Linear(expert_dim, 32), nn.ReLU(), nn.Linear(32, 1))
        self.tower_cvr = nn.Sequential(nn.Linear(expert_dim, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(
        self,
        dense_x: torch.Tensor,
        cand_emb: torch.Tensor,
        hist_emb: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        user_interest = self.din(cand_emb, hist_emb, hist_mask)
        fused = self.input_norm(torch.cat([dense_x, cand_emb, user_interest], dim=-1))

        # Stack experts: [B, num_experts, expert_dim]
        expert_outs = torch.stack([exp(fused) for exp in self.experts], dim=1)
        w_ctr = torch.softmax(self.gate_ctr(fused), dim=-1).unsqueeze(-1)
        w_cvr = torch.softmax(self.gate_cvr(fused), dim=-1).unsqueeze(-1)

        h_ctr = torch.sum(expert_outs * w_ctr, dim=1)
        h_cvr = torch.sum(expert_outs * w_cvr, dim=1)

        pctr = torch.sigmoid(self.tower_ctr(h_ctr)).squeeze(-1)
        pcvr = torch.sigmoid(self.tower_cvr(h_cvr)).squeeze(-1)
        return pctr, pcvr


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.5
    return float(roc_auc_score(y_true, y_score))


def train_and_export_din_mmoe(data_dir: Path | None = None, epochs: int = 8, batch_size: int = 256) -> dict[str, Any]:
    torch.manual_seed(42)
    np.random.seed(42)

    base = data_dir or (PROJECT_ROOT / "data")
    processed = base / "processed"
    idx_dir = base / "indices"
    model_dir = base / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    spec = FeatureSpec(PROJECT_ROOT / "configs" / "feature_spec.yaml")
    products_df = pd.read_parquet(processed / "products.parquet")
    users_df = pd.read_parquet(processed / "users.parquet")
    train_df = pd.read_parquet(processed / "examples_train.parquet").reset_index(drop=True)
    test_df = pd.read_parquet(processed / "examples_test.parquet").reset_index(drop=True)

    products_map = products_df.set_index("product_id").to_dict("index")
    users_map = users_df.set_index("user_id").to_dict("index")
    with (idx_dir / "bm25_index.pkl").open("rb") as f:
        bm25_bundle = pickle.load(f)
    encoder = load_encoder(idx_dir)
    embeddings = np.load(idx_dir / "product_embeddings.npy")
    with (idx_dir / "product_id_order.json").open("r", encoding="utf-8") as f:
        pid_order = json.load(f)
    pid_to_idx = {pid: i for i, pid in enumerate(pid_order)}

    X_tr, c_tr, h_tr, m_tr = build_feature_matrix(train_df, products_map, users_map, bm25_bundle, encoder, embeddings, pid_to_idx, spec)
    X_te, c_te, h_te, m_te = build_feature_matrix(test_df, products_map, users_map, bm25_bundle, encoder, embeddings, pid_to_idx, spec)

    y_ctr_tr = train_df["clicked"].to_numpy(dtype=np.float32)
    y_cvr_tr = train_df["converted"].to_numpy(dtype=np.float32)
    y_ctr_te = test_df["clicked"].to_numpy(dtype=np.float32)
    y_cvr_te = test_df["converted"].to_numpy(dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    emb_dim = int(embeddings.shape[1])
    model = DINMMoERanker(num_dense=spec.num_dense_features, emb_dim=emb_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    bce = nn.BCELoss()

    ds = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(c_tr),
        torch.from_numpy(h_tr),
        torch.from_numpy(m_tr),
        torch.from_numpy(y_ctr_tr),
        torch.from_numpy(y_cvr_tr),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for bx, bc, bh, bm, b_ctr, b_ctcvr in loader:
            bx, bc, bh, bm = bx.to(device), bc.to(device), bh.to(device), bm.to(device)
            b_ctr, b_ctcvr = b_ctr.to(device), b_ctcvr.to(device)
            optimizer.zero_grad()
            pctr, pcvr = model(bx, bc, bh, bm)
            pctcvr = (pctr * pcvr).clamp(1e-6, 1.0 - 1e-6)
            pctr_c = pctr.clamp(1e-6, 1.0 - 1e-6)
            loss = bce(pctr_c, b_ctr) + 1.2 * bce(pctcvr, b_ctcvr)
            loss.backward()
            optimizer.step()

    model.eval()
    model_cpu = model.to("cpu")
    with torch.no_grad():
        pt_ctr, pt_cvr = model_cpu(
            torch.from_numpy(X_te),
            torch.from_numpy(c_te),
            torch.from_numpy(h_te),
            torch.from_numpy(m_te),
        )
    pt_ctr_np = pt_ctr.numpy()
    pt_cvr_np = pt_cvr.numpy()
    pt_ctcvr_np = pt_ctr_np * pt_cvr_np

    ctr_auc = _safe_auc(y_ctr_te, pt_ctr_np)
    ctcvr_auc = _safe_auc(y_cvr_te, pt_ctcvr_np)

    # Export to ONNX via in-memory buffer for Unicode Windows path safety
    import io

    onnx_path = model_dir / "din_mmoe.onnx"
    dummy_x = torch.from_numpy(X_te[:4])
    dummy_c = torch.from_numpy(c_te[:4])
    dummy_h = torch.from_numpy(h_te[:4])
    dummy_m = torch.from_numpy(m_te[:4])
    buf = io.BytesIO()
    torch.onnx.export(
        model_cpu,
        (dummy_x, dummy_c, dummy_h, dummy_m),
        buf,
        input_names=["dense_x", "cand_emb", "hist_emb", "hist_mask"],
        output_names=["pctr", "pcvr"],
        dynamic_axes={
            "dense_x": {0: "batch"},
            "cand_emb": {0: "batch"},
            "hist_emb": {0: "batch"},
            "hist_mask": {0: "batch"},
            "pctr": {0: "batch"},
            "pcvr": {0: "batch"},
        },
        opset_version=17,
        dynamo=False,
    )
    onnx_bytes = buf.getvalue()
    onnx_path.write_bytes(onnx_bytes)

    # ONNX Runtime verification & batch-100 latency benchmark
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_bytes, sess_options=opts, providers=["CPUExecutionProvider"])
    ort_ctr, ort_cvr = sess.run(
        None,
        {"dense_x": X_te, "cand_emb": c_te, "hist_emb": h_te, "hist_mask": m_te},
    )
    max_abs_diff = float(max(np.max(np.abs(pt_ctr_np - ort_ctr)), np.max(np.abs(pt_cvr_np - ort_cvr))))

    n_b = min(100, len(X_te))
    bench_feed = {"dense_x": X_te[:n_b], "cand_emb": c_te[:n_b], "hist_emb": h_te[:n_b], "hist_mask": m_te[:n_b]}
    for _ in range(10):
        sess.run(None, bench_feed)
    t0 = time.perf_counter()
    iters = 100
    for _ in range(iters):
        sess.run(None, bench_feed)
    avg_batch100_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    metrics = {
        "model": "DIN-MMoE-ESMM-ONNX",
        "device_used": str(device),
        "epochs": epochs,
        "test_ctr_auc": round(ctr_auc, 5),
        "test_ctcvr_auc": round(ctcvr_auc, 5),
        "onnx_max_abs_diff": max_abs_diff,
        "onnx_batch100_avg_ms": round(avg_batch100_ms, 4),
    }
    with (model_dir / "din_mmoe_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch DIN-MMoE-ESMM multi-task ranker and export ONNX.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    metrics = train_and_export_din_mmoe(Path(args.data_dir) if args.data_dir else None, epochs=args.epochs)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
