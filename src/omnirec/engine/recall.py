"""Parallel 4-Channel Candidate Recall (BM25, Dense ANN, Item-CF, Ads) with RRF Fusion."""
from __future__ import annotations

import asyncio
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from cachetools import TTLCache
import faiss
import numpy as np

from omnirec.engine.encoder import CompactTextEncoder, load_encoder  # noqa: F401
from offline.feature_engineering import tokenize
from omnirec.infra.chaos import ChaosController
from omnirec.infra.circuit_breaker import CircuitBreaker


@dataclass
class RecallCandidate:
    product_id: str
    sources: list[str] = field(default_factory=list)
    bm25_score: float = 0.0
    dense_score: float = 0.0
    i2i_score: float = 0.0
    ad_recall_score: float = 0.0
    rrf_score: float = 0.0


class MultiChannelRecallEngine:
    """Loads prebuilt offline indices and executes parallel recall with per-channel timeout isolation."""

    def __init__(
        self,
        indices_dir: Path,
        products_map: dict[str, dict[str, Any]],
        vector_breaker: CircuitBreaker,
        chaos: ChaosController,
        rrf_k: int = 60,
    ) -> None:
        self.indices_dir = indices_dir
        self.products_map = products_map
        self.vector_breaker = vector_breaker
        self.chaos = chaos
        self.rrf_k = rrf_k

        with (indices_dir / "bm25_index.pkl").open("rb") as f:
            bm25_bundle = pickle.load(f)
        self.bm25 = bm25_bundle["bm25"]
        self.bm25_pids: list[str] = bm25_bundle["product_ids"]

        self.bm25_positions = {p: i for i, p in enumerate(self.bm25_pids)}
        self.encoder = load_encoder(indices_dir)
        self.embeddings: np.ndarray = np.load(indices_dir / "product_embeddings.npy")
        with (indices_dir / "product_id_order.json").open("r", encoding="utf-8") as f:
            self.pid_order: list[str] = json.load(f)
        self.pid_to_idx: dict[str, int] = {pid: i for i, pid in enumerate(self.pid_order)}
        raw_faiss = (indices_dir / "faiss.index").read_bytes()
        self.faiss_index = faiss.deserialize_index(np.frombuffer(raw_faiss, dtype=np.uint8))

        with (indices_dir / "item_cf.json").open("r", encoding="utf-8") as f:
            self.item_cf: dict[str, list[list[Any]]] = json.load(f)

        with (indices_dir / "hot_fallback.json").open("r", encoding="utf-8") as f:
            self.hot_fallback: dict[str, Any] = json.load(f)

        # User-independent query-level caches (decoupled from per-user ranking)
        self._bm25_query_cache: TTLCache[tuple[str, int], list[tuple[str, float]]] = TTLCache(maxsize=2048, ttl=120.0)
        self._query_vec_cache: TTLCache[str, np.ndarray] = TTLCache(maxsize=2048, ttl=120.0)
        self._dense_query_cache: TTLCache[tuple[str, int], list[tuple[str, float]]] = TTLCache(maxsize=2048, ttl=120.0)

        # Pre-index active ad catalog by category for fast ad recall
        self.ads_by_category: dict[str, list[str]] = {}
        self.all_ad_pids: list[str] = []
        for pid, prod in self.products_map.items():
            if prod.get("is_ad") and int(prod.get("stock", 0)) > 0 and float(prod.get("ad_daily_budget", 0.0)) > 0:
                self.all_ad_pids.append(pid)
                cat = str(prod.get("category", "general")).lower()
                self.ads_by_category.setdefault(cat, []).append(pid)

    def _encode_single_query(self, q: str) -> np.ndarray:
        key = q.strip().lower()
        cached = self._query_vec_cache.get(key)
        if cached is not None:
            return cached
        vec = self.encoder.encode([q])[0]
        self._query_vec_cache[key] = vec
        return vec

    def bm25_recall(self, queries: list[str], top_k: int = 60) -> list[tuple[str, float]]:
        merged: dict[str, float] = {}
        for q in queries:
            q_key = (q.strip().lower(), top_k)
            cached = self._bm25_query_cache.get(q_key)
            if cached is None:
                toks = tokenize(q)
                if not toks:
                    cached = []
                else:
                    scores = self.bm25.get_scores(toks)
                    if len(scores) == 0:
                        cached = []
                    else:
                        k = min(top_k, len(scores))
                        top_indices = np.argpartition(scores, -k)[-k:]
                        q_items = [(self.bm25_pids[int(idx)], float(scores[idx])) for idx in top_indices if float(scores[idx]) > 0.0]
                        q_items.sort(key=lambda x: x[1], reverse=True)
                        cached = q_items[:top_k]
                self._bm25_query_cache[q_key] = cached
            for pid, sc in cached:
                if sc > merged.get(pid, 0.0):
                    merged[pid] = sc
        ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    async def dense_recall(self, queries: list[str], top_k: int = 60, timeout_ms: float = 35.0) -> list[tuple[str, float]]:
        async def _run() -> list[tuple[str, float]]:
            await self.chaos.maybe_inject("vector_recall")
            valid_q = [q for q in queries if q.strip()]
            if not valid_q:
                return []
            merged: dict[str, float] = {}
            k = min(top_k, len(self.pid_order))
            for q in valid_q:
                q_key = (q.strip().lower(), k)
                cached = self._dense_query_cache.get(q_key)
                if cached is None:
                    q_vec = self._encode_single_query(q)[None, :]
                    sims, idxs = self.faiss_index.search(q_vec, k)
                    cached = [
                        (self.pid_order[int(idx)], float(sc))
                        for sc, idx in zip(sims[0], idxs[0])
                        if idx >= 0
                    ]
                    self._dense_query_cache[q_key] = cached
                for pid, fsc in cached:
                    if fsc > merged.get(pid, -1.0):
                        merged[pid] = fsc
            ranked = sorted(merged.items(), key=lambda x: x[1], reverse=True)
            return ranked[:top_k]

        return await self.vector_breaker.call(_run, timeout_ms=timeout_ms)

    def i2i_recall(self, recent_item_ids: list[str], top_k: int = 40) -> list[tuple[str, float]]:
        if not recent_item_ids:
            return []
        scores: dict[str, float] = {}
        recent_set = set(recent_item_ids)
        for rank_i, seed_pid in enumerate(recent_item_ids[:6]):
            decay = 1.0 / (1.0 + 0.35 * rank_i)
            for nbr_pid, sim in self.item_cf.get(seed_pid, []):
                if nbr_pid in recent_set:
                    continue
                scores[nbr_pid] = scores.get(nbr_pid, 0.0) + float(sim) * decay
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]

    def ads_recall(self, query: str, target_categories: list[str], top_k: int = 20) -> list[tuple[str, float]]:
        pool: list[str] = []
        if target_categories:
            for cat in target_categories:
                pool.extend(self.ads_by_category.get(cat.lower(), []))
        if not pool:
            pool = self.all_ad_pids

        q_toks = set(tokenize(query))
        scored: list[tuple[str, float]] = []
        for pid in pool:
            prod = self.products_map.get(pid)
            if not prod:
                continue
            title_toks = set(tokenize(f"{prod.get('title', '')} {prod.get('brand', '')} {prod.get('category', '')}"))
            overlap = (len(q_toks & title_toks) / max(len(q_toks), 1)) if q_toks else 0.25
            if q_toks and overlap <= 0.0:
                continue
            ad_score = 0.65 * overlap + 0.35 * min(float(prod.get("ad_bid", 0.0)) / 3.0, 1.0)
            scored.append((pid, ad_score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_static_fallback_pids(self, categories: list[str], top_k: int = 20) -> list[str]:
        by_cat = self.hot_fallback.get("by_category", {})
        if categories:
            out: list[str] = []
            for c in categories:
                out.extend(by_cat.get(c.lower(), []))
            if out:
                return list(dict.fromkeys(out))[:top_k]
        return list(self.hot_fallback.get("global", []))[:top_k]

    async def parallel_recall(
        self,
        queries: list[str],
        recent_item_ids: list[str],
        target_categories: list[str],
        top_k_per_channel: int = 60,
        enable_ads: bool = True,
        timeout_ms: float = 35.0,
    ) -> tuple[list[RecallCandidate], list[str]]:
        """Execute all 4 channels concurrently; gracefully isolate vector failure without crashing request."""
        degraded_reasons: list[str] = []
        primary_query = queries[0] if queries else ""

        async def _bm25_task() -> list[tuple[str, float]]:
            return self.bm25_recall(queries, top_k=top_k_per_channel)

        async def _i2i_task() -> list[tuple[str, float]]:
            return self.i2i_recall(recent_item_ids, top_k=max(20, top_k_per_channel // 2))

        async def _ads_task() -> list[tuple[str, float]]:
            if not enable_ads:
                return []
            return self.ads_recall(primary_query, target_categories, top_k=20)

        results = await asyncio.gather(
            _bm25_task(),
            self.dense_recall(queries, top_k=top_k_per_channel, timeout_ms=timeout_ms),
            _i2i_task(),
            _ads_task(),
            return_exceptions=True,
        )

        channel_names = ["bm25", "dense", "i2i", "ads"]
        channel_lists: dict[str, list[tuple[str, float]]] = {}
        for cname, res in zip(channel_names, results):
            if isinstance(res, Exception):
                degraded_reasons.append(f"{cname}_recall_failed:{type(res).__name__}")
                channel_lists[cname] = []
            else:
                channel_lists[cname] = res

        # Context-aware RRF Fusion:
        # - Pretrained BGE bi-encoder balances semantic + lexical recall for maximum Recall@50
        # - Compact SVD fallback keeps lexical BM25 dominant in Search mode
        # - Pure Feed mode (empty query) prioritizes Item-CF collaborative recall
        merged: dict[str, RecallCandidate] = {}
        is_search_mode = bool(primary_query.strip())
        is_bge = getattr(self.encoder, "encoder_type", "svd") == "bge"
        if not is_search_mode:
            channel_weights = {"bm25": 0.5, "dense": 0.9, "i2i": 1.6, "ads": 0.55}
        elif is_bge:
            channel_weights = {"bm25": 1.15, "dense": 1.45, "i2i": 0.08, "ads": 0.25}
        else:
            channel_weights = {"bm25": 2.2, "dense": 0.65, "i2i": 0.12, "ads": 0.40}
        for cname, items in channel_lists.items():
            w = channel_weights[cname]
            for rank_idx, (pid, raw_score) in enumerate(items, start=1):
                cand = merged.get(pid)
                if cand is None:
                    cand = RecallCandidate(product_id=pid)
                    merged[pid] = cand
                if cname not in cand.sources:
                    cand.sources.append(cname)
                cand.rrf_score += w / (self.rrf_k + rank_idx)
                if cname == "bm25":
                    cand.bm25_score = max(cand.bm25_score, raw_score)
                elif cname == "dense":
                    cand.dense_score = raw_score
                elif cname == "i2i":
                    cand.i2i_score = max(cand.i2i_score, raw_score)
                elif cname == "ads":
                    cand.ad_recall_score = max(cand.ad_recall_score, raw_score)

        # Recall membership and ranking features are distinct. For rewrites take
        # the maximum across queries, including scores outside each channel's top K.
        candidates = list(merged.values())
        if not candidates:
            return [], degraded_reasons
        if not isinstance(results[0], Exception):
            missing = [c for c in candidates if "bm25" not in c.sources or len(queries) > 1]
            positions = [self.bm25_positions[c.product_id] for c in missing]
            if positions:
                for q in queries:
                    scores = self.bm25.get_batch_scores(tokenize(q), positions)
                    for c, score in zip(missing, scores):
                        c.bm25_score = max(c.bm25_score, float(score))
        if primary_query.strip() and not isinstance(results[1], Exception):
            missing = [c for c in candidates if "dense" not in c.sources or len(queries) > 1]
            if missing:
                positions = [self.pid_to_idx[c.product_id] for c in missing]
                vectors = np.stack([self._encode_single_query(q) for q in queries if q.strip()])
                scores = (self.embeddings[positions] @ vectors.T).max(axis=1)
                for c, score in zip(missing, scores):
                    c.dense_score = float(score)

        fused = sorted(merged.values(), key=lambda c: c.rrf_score, reverse=True)
        return fused, degraded_reasons
