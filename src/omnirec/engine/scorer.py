"""ONNX Runtime Multi-Model Batch Scorer (LightGBM LambdaRank + DIN-MMoE pCTR/pCVR) + L2 Lite Fallback."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

from omnirec.engine.heuristic_ranker import score_candidates as score_heuristic_candidates
from omnirec.infra.chaos import ChaosController
from omnirec.infra.circuit_breaker import CircuitBreaker


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _normalize_candidates_for_heuristic(candidates: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Adapt hydrated mixer candidates (with nested `product`) or flat dicts for heuristic_ranker."""
    normalized: list[dict[str, Any]] = []
    for c in candidates:
        if "title" in c and "brand" in c:
            normalized.append(c)
            continue
        prod = c.get("product")
        if prod is None:
            title = str(c.get("title", "") or "")
            brand = str(c.get("brand", "") or "")
        elif isinstance(prod, dict):
            title = str(prod.get("title", "") or "")
            brand = str(prod.get("brand", "") or "")
        else:
            title = str(getattr(prod, "title", "") or "")
            brand = str(getattr(prod, "brand", "") or "")
        normalized.append(
            {
                "title": title,
                "brand": brand,
                "rrf_score": c.get("rrf_score", 0.0),
                "recall_sources": c.get("recall_sources") or (),
            }
        )
    return normalized


class ONNXBatchScorer:
    """High-throughput ONNX Runtime scorer with automatic L2 Heuristic Learning (v3) fallback."""

    def __init__(
        self,
        models_dir: Path,
        onnx_breaker: CircuitBreaker,
        chaos: ChaosController,
        lgbm_weight: float = 0.55,
        ctr_weight: float = 0.25,
        cvr_weight: float = 0.20,
    ) -> None:
        self.onnx_breaker = onnx_breaker
        self.chaos = chaos
        self.lgbm_weight = lgbm_weight
        self.ctr_weight = ctr_weight
        self.cvr_weight = cvr_weight

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1

        lgbm_path = models_dir / "lgbm_ranker.onnx"
        din_path = models_dir / "din_mmoe.onnx"
        self.lgbm_sess = ort.InferenceSession(lgbm_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"]) if lgbm_path.exists() else None
        self.din_sess = ort.InferenceSession(din_path.read_bytes(), sess_options=opts, providers=["CPUExecutionProvider"]) if din_path.exists() else None
        self.lgbm_in_name = self.lgbm_sess.get_inputs()[0].name if self.lgbm_sess else "dense_input"

    def score_lite_fallback(
        self,
        dense_x: np.ndarray,
        query: str | None = None,
        candidates: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """L2 fast fallback when ONNX scorer times out or circuit breaker is OPEN.

        Uses the frozen white-box Heuristic Learning ranker (v3) whenever `query` and
        `candidates` are provided (preserving its exact ranking order via monotonic
        sigmoid calibration into (0, 1)), and falls back to the legacy linear formula
        when called with `dense_x` alone (or if heuristic scoring fails).
        """
        if len(dense_x) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty

        # Feature indices per configs/feature_spec.yaml:
        # 0: bm25_score_norm, 1: dense_cosine, 2: title_exact_overlap, 8: rating_norm,
        # 10: item_hist_ctr, 11: item_hist_cvr, 13: user_cat_affinity, 17: agent_pref_match
        rating = dense_x[:, 8]
        hist_ctr = np.clip(dense_x[:, 10], 0.01, 0.9)
        hist_cvr = np.clip(dense_x[:, 11], 0.005, 0.5)
        cat_aff = dense_x[:, 13]

        rel: np.ndarray | None = None
        if query is not None and candidates is not None and len(candidates) == len(dense_x):
            try:
                norm_cands = _normalize_candidates_for_heuristic(candidates)
                raw_hl = np.asarray(score_heuristic_candidates(query, dense_x, norm_cands), dtype=np.float32).reshape(-1)
                if raw_hl.shape == (len(dense_x),) and np.all(np.isfinite(raw_hl)):
                    rel = _sigmoid(raw_hl).astype(np.float32)
            except Exception:
                rel = None

        if rel is None:
            bm25 = dense_x[:, 0] / 5.0
            dense = np.clip(dense_x[:, 1], 0.0, 1.0)
            overlap = dense_x[:, 2]
            pref = dense_x[:, 17]
            rel = np.clip(0.38 * bm25 + 0.24 * dense + 0.22 * overlap + 0.10 * rating + 0.06 * pref, 0.0, 1.0)

        pctr = np.clip(0.55 * hist_ctr + 0.30 * rel + 0.15 * cat_aff, 0.01, 0.95)
        pcvr = np.clip(0.55 * hist_cvr + 0.35 * rel + 0.10 * rating, 0.005, 0.75)
        fused = self.lgbm_weight * rel + self.ctr_weight * pctr + self.cvr_weight * pcvr
        return rel.astype(np.float32), pctr.astype(np.float32), pcvr.astype(np.float32), fused.astype(np.float32)

    async def score_batch(
        self,
        dense_x: np.ndarray,
        cand_emb: np.ndarray,
        hist_emb: np.ndarray,
        hist_mask: np.ndarray,
        timeout_ms: float = 25.0,
        query: str | None = None,
        candidates: Sequence[dict[str, Any]] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool, str | None]:
        """Returns (relevance, pctr, pcvr, fused_score, used_fallback, reason)."""
        if len(dense_x) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty, empty, False, None

        async def _infer() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            await self.chaos.maybe_inject("onnx_ranker")
            if self.lgbm_sess is None or self.din_sess is None:
                raise RuntimeError("ONNX models not loaded")

            raw_rel = self.lgbm_sess.run(None, {self.lgbm_in_name: dense_x})[0].reshape(-1).astype(np.float32)
            # Residual relevance fusion: combines LightGBM non-linear interactions with smooth
            # BGE semantic cosine (dense_x[:, 1]) and log-BM25 (dense_x[:, 0]) to prevent
            # tree extrapolation drift on out-of-distribution recall negatives.
            lgbm_prob = _sigmoid(raw_rel * 0.5)
            dense_sim = np.clip(dense_x[:, 1], 0.0, 1.0)
            bm25_norm = np.clip(dense_x[:, 0] / 4.5, 0.0, 1.0)
            rel_prob = (0.42 * lgbm_prob + 0.42 * dense_sim + 0.16 * bm25_norm).astype(np.float32)

            pctr, pcvr = self.din_sess.run(
                None,
                {
                    "dense_x": dense_x,
                    "cand_emb": cand_emb,
                    "hist_emb": hist_emb,
                    "hist_mask": hist_mask,
                },
            )
            pctr = np.clip(pctr.reshape(-1).astype(np.float32), 0.001, 0.999)
            pcvr = np.clip(pcvr.reshape(-1).astype(np.float32), 0.001, 0.999)
            fused = self.lgbm_weight * rel_prob + self.ctr_weight * pctr + self.cvr_weight * pcvr
            return rel_prob, pctr, pcvr, fused

        try:
            rel, pctr, pcvr, fused = await self.onnx_breaker.call(_infer, timeout_ms=timeout_ms)
            return rel, pctr, pcvr, fused, False, None
        except Exception as exc:
            rel, pctr, pcvr, fused = self.score_lite_fallback(dense_x, query=query, candidates=candidates)
            return rel, pctr, pcvr, fused, True, f"onnx_fallback:{type(exc).__name__}"
