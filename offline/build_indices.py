"""Build multi-channel offline retrieval indices and static L3 fallback pool.

Supports two dense encoders:
  - --encoder svd : Zero-network 64-dim TF-IDF + TruncatedSVD (fast CI / tests)
  - --encoder bge : Pretrained BAAI/bge-small-en-v1.5 384-dim bi-encoder (GPU fp16 on RTX 4060)
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from offline.feature_engineering import FeatureSpec, tokenize
from omnirec.engine.encoder import BGETextEncoder, CompactTextEncoder, save_encoder


def _topk_semantic_neighbors(embeddings: np.ndarray, k: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Compute top-k cosine neighbors using GPU fp16 matmul when CUDA is available, else Faiss CPU."""
    n = embeddings.shape[0]
    k = min(k, n)
    if torch.cuda.is_available() and n >= 1000:
        device = torch.device("cuda")
        emb_t = torch.from_numpy(embeddings).to(device=device, dtype=torch.float16)
        all_sims = np.zeros((n, k), dtype=np.float32)
        all_idxs = np.zeros((n, k), dtype=np.int64)
        chunk = 2048
        with torch.no_grad():
            for start in range(0, n, chunk):
                end = min(start + chunk, n)
                sims = torch.matmul(emb_t[start:end], emb_t.T)
                vals, idxs = torch.topk(sims, k=k, dim=1)
                all_sims[start:end] = vals.float().cpu().numpy()
                all_idxs[start:end] = idxs.cpu().numpy()
        del emb_t
        torch.cuda.empty_cache()
        return all_sims, all_idxs

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    sims, idxs = index.search(embeddings, k)
    return sims, idxs


def _build_item_cf(
    users_df: pd.DataFrame,
    products_df: pd.DataFrame,
    embeddings: np.ndarray,
    pid_order: list[str],
    top_k: int = 20,
) -> dict[str, list[tuple[str, float]]]:
    """Compute I2I co-occurrence similarity augmented with semantic neighbors for cold items."""
    item_counts: Counter[str] = Counter()
    co_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for row in users_df.itertuples(index=False):
        seq = [str(p) for p in row.recent_item_ids]
        unique_seq = list(dict.fromkeys(seq))
        for p in unique_seq:
            item_counts[p] += 1
        for i, p1 in enumerate(unique_seq):
            for j, p2 in enumerate(unique_seq):
                if i != j:
                    co_counts[p1][p2] += 1

    i2i: dict[str, list[tuple[str, float]]] = {}
    for p1, nbrs in co_counts.items():
        scored: list[tuple[str, float]] = []
        for p2, c12 in nbrs.items():
            denom = math.sqrt(max(item_counts[p1] * item_counts[p2], 1))
            scored.append((p2, round(float(c12 / denom), 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        i2i[p1] = scored[:top_k]

    sims, idxs = _topk_semantic_neighbors(embeddings, k=min(16, len(pid_order)))
    for row_i, pid in enumerate(pid_order):
        existing = {p for p, _ in i2i.get(pid, [])}
        merged = list(i2i.get(pid, []))
        for sim_val, nbr_i in zip(sims[row_i], idxs[row_i]):
            if nbr_i < 0:
                continue
            nbr_pid = pid_order[int(nbr_i)]
            if nbr_pid == pid or nbr_pid in existing:
                continue
            merged.append((nbr_pid, round(float(max(sim_val, 0.0) * 0.65), 4)))
            existing.add(nbr_pid)
            if len(merged) >= top_k:
                break
        i2i[pid] = merged[:top_k]
    return i2i


def build_all_indices(
    data_dir: Path | None = None,
    encoder_type: str = "svd",
    bge_model: str = "BAAI/bge-small-en-v1.5",
    batch_size: int = 256,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    base = data_dir or (PROJECT_ROOT / "data")
    processed = base / "processed"
    idx_dir = base / "indices"
    idx_dir.mkdir(parents=True, exist_ok=True)

    spec = FeatureSpec(PROJECT_ROOT / "configs" / "feature_spec.yaml")
    products_df = pd.read_parquet(processed / "products.parquet")
    users_df = pd.read_parquet(processed / "users.parquet")

    pid_order = [str(p) for p in products_df["product_id"].tolist()]
    corpus_texts: list[str] = []
    tokenized_corpus: list[list[str]] = []
    for row in products_df.itertuples(index=False):
        # Structured product passage for pretrained bi-encoder (title + brand + color + bullets)
        passage = f"{row.title}. Brand: {row.brand}. Color: {row.color}. {row.bullet_point[:220]}"
        corpus_texts.append(passage)
        tokenized_corpus.append(tokenize(f"{row.title} {row.brand} {row.color} {row.category} {row.bullet_point}"))

    # 1. BM25 lexical index
    bm25 = BM25Okapi(tokenized_corpus)
    with (idx_dir / "bm25_index.pkl").open("wb") as f:
        pickle.dump({"bm25": bm25, "product_ids": pid_order}, f)

    # 2. Dense encoder + Faiss IndexFlatIP
    device_used = "cpu"
    if encoder_type == "bge":
        hf_cache = cache_dir or base / "raw_hf"
        hf_cache.mkdir(parents=True, exist_ok=True)
        encoder = BGETextEncoder(model_name=bge_model, cache_folder=hf_cache, use_fp16=True)
        device_used = encoder.device
        embeddings = encoder.encode_passages(corpus_texts, batch_size=batch_size, show_progress=False)
    else:
        encoder = CompactTextEncoder(embedding_dim=spec.embedding_dim)
        embeddings = encoder.fit_transform(corpus_texts)

    save_encoder(encoder, idx_dir)
    np.save(idx_dir / "product_embeddings.npy", embeddings)
    with (idx_dir / "product_id_order.json").open("w", encoding="utf-8") as f:
        json.dump(pid_order, f)

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
    # Use serialize_index + Python bytes I/O to support Unicode Windows paths
    (idx_dir / "faiss.index").write_bytes(faiss.serialize_index(faiss_index).tobytes())

    # 3. Item-CF I2I table
    item_cf = _build_item_cf(users_df, products_df, embeddings, pid_order)
    with (idx_dir / "item_cf.json").open("w", encoding="utf-8") as f:
        json.dump(item_cf, f)

    # 4. Precomputed L3 Static Hot/Category Fallback Pool
    in_stock = products_df[products_df["stock"] > 0].copy()
    in_stock["hot_score"] = in_stock["rating"] * np.log1p(in_stock["review_count"]) * (1.0 + in_stock["item_hist_ctr"] * 4.0)
    in_stock = in_stock.sort_values("hot_score", ascending=False)
    hot_fallback: dict[str, Any] = {
        "global": in_stock["product_id"].head(50).astype(str).tolist(),
        "by_category": {},
    }
    for cat, grp in in_stock.groupby("category"):
        hot_fallback["by_category"][str(cat)] = grp["product_id"].head(30).astype(str).tolist()
    with (idx_dir / "hot_fallback.json").open("w", encoding="utf-8") as f:
        json.dump(hot_fallback, f, indent=2)

    return {
        "encoder_type": encoder_type,
        "bge_model": bge_model if encoder_type == "bge" else "tfidf-svd",
        "device_used": device_used,
        "num_products_indexed": len(pid_order),
        "embedding_dim": int(embeddings.shape[1]),
        "num_item_cf_keys": len(item_cf),
        "num_fallback_categories": len(hot_fallback["by_category"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build BM25, Faiss, Item-CF, and L3 fallback indices.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--encoder", choices=["svd", "bge"], default="svd")
    parser.add_argument("--bge-model", type=str, default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    summary = build_all_indices(
        Path(args.data_dir) if args.data_dir else None,
        encoder_type=args.encoder,
        bge_model=args.bge_model,
        batch_size=args.batch_size,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
