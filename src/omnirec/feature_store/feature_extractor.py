"""Online Feature Extractor strictly reusing offline/feature_engineering.py (zero skew)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from offline.feature_engineering import (
    FeatureSpec,
    extract_dense_feature_dict,
    vectorize_feature_dicts,
)


class OnlineFeatureExtractor:
    """Assembles dense & sequence tensors for ONNX Runtime using the exact offline FG schema."""

    def __init__(self, spec_path: str | Path) -> None:
        self.spec = FeatureSpec(spec_path)

    def build_batch(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        user_profile: Mapping[str, Any],
        embeddings: np.ndarray,
        pid_to_idx: Mapping[str, int],
        budget_max: float | None = None,
        agent_preferences: Mapping[str, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = len(candidates)
        dim = int(embeddings.shape[1]) if embeddings.ndim == 2 else self.spec.embedding_dim
        hist_len = self.spec.history_len

        cand_embs = np.zeros((n, dim), dtype=np.float32)
        hist_embs = np.zeros((n, hist_len, dim), dtype=np.float32)
        hist_masks = np.zeros((n, hist_len), dtype=np.float32)

        # Build user history tensor once per request and broadcast
        recent = [str(r) for r in user_profile.get("recent_item_ids", [])][:hist_len]
        u_hist_single = np.zeros((hist_len, dim), dtype=np.float32)
        u_mask_single = np.zeros((hist_len,), dtype=np.float32)
        valid_last3: list[np.ndarray] = []
        for h_i, r_pid in enumerate(recent):
            r_idx = pid_to_idx.get(r_pid)
            if r_idx is not None:
                vec = embeddings[r_idx]
                u_hist_single[h_i] = vec
                u_mask_single[h_i] = 1.0
                if len(valid_last3) < 3:
                    valid_last3.append(vec)

        if n > 0:
            hist_embs[:] = u_hist_single[None, :, :]
            hist_masks[:] = u_mask_single[None, :]

        merged_prefs: dict[str, Any] = dict(user_profile.get("agent_preferences") or {})
        if agent_preferences:
            for k, v in agent_preferences.items():
                if v:
                    merged_prefs[k] = v

        feat_dicts: list[dict[str, float]] = []
        for i, cand in enumerate(candidates):
            pid = str(cand["product_id"])
            p_idx = pid_to_idx.get(pid)
            p_vec = embeddings[p_idx] if p_idx is not None else np.zeros(dim, dtype=np.float32)
            cand_embs[i] = p_vec
            seq_last3 = float(np.mean([np.dot(p_vec, v) for v in valid_last3])) if valid_last3 else 0.0

            fd = extract_dense_feature_dict(
                query=query,
                product=cand["product"],
                user_profile=user_profile,
                bm25_score=float(cand.get("bm25_score", 0.0)),
                dense_cosine=float(cand.get("dense_score", 0.0)),
                budget_max=budget_max,
                seq_last3_cosine=seq_last3,
                agent_preferences=merged_prefs or None,
            )
            feat_dicts.append(fd)

        dense_x = vectorize_feature_dicts(self.spec, feat_dicts)
        return dense_x, cand_embs, hist_embs, hist_masks
