"""Unit & end-to-end smoke tests for the Heuristic Learning ranker harness."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_PROJECT_ROOT / "src"), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pytest

from eval.heuristic_ranker.evaluate import evaluate_snapshot
from eval.heuristic_ranker.gate import DEFAULT_TARGET, check_static_gate, run_all_gates
from eval.heuristic_ranker.slice_errors import build_error_report


def _make_mock_snapshot(path: Path, n_queries: int = 8, pool_size: int = 20) -> Path:
    rng = np.random.default_rng(42)
    records = []
    for q_idx in range(n_queries):
        pids = [f"P{q_idx}_{i:03d}" for i in range(pool_size)]
        dense_x = rng.uniform(0.0, 1.0, size=(pool_size, 18)).astype(np.float32)
        dense_x[:, 0] *= 4.0  # bm25_score_norm
        # Make first 3 items exact matches with stronger signals
        dense_x[:3, 0] = rng.uniform(2.8, 4.2, size=3)
        dense_x[:3, 1] = rng.uniform(0.75, 0.95, size=3)
        dense_x[:3, 2] = rng.uniform(0.70, 1.0, size=3)

        cands = [
            {
                "product_id": pids[i],
                "title": f"Wireless Headphones Model {i}" if i < 6 else f"Replacement Cable for Headphones {i}",
                "brand": "sony" if i % 2 == 0 else "generic",
                "category": "audio",
                "color": "black",
                "price": float(30.0 + i * 5),
                "rating": 4.4,
                "review_count": 200 + i * 10,
                "bm25_score": float(dense_x[i, 0]),
                "dense_score": float(dense_x[i, 1]),
                "rrf_score": float(1.0 / (60 + i + 1)),
                "recall_sources": ["bm25", "dense"],
            }
            for i in range(pool_size)
        ]
        truth = {pids[0]: 3, pids[1]: 3, pids[2]: 2, pids[3]: 1, pids[4]: 0, pids[6]: 0}
        rrf = np.array([c["rrf_score"] for c in cands], dtype=np.float32)
        onnx_rel = np.clip(0.5 * dense_x[:, 1] + 0.3 * (dense_x[:, 0] / 4.5) + 0.2 * dense_x[:, 2], 0.0, 1.0)
        onnx_full = np.clip(0.7 * onnx_rel + 0.3 * dense_x[:, 10], 0.0, 1.0)
        l2_v0 = np.clip(0.38 * (dense_x[:, 0] / 5.0) + 0.24 * dense_x[:, 1] + 0.22 * dense_x[:, 2] + 0.10 * dense_x[:, 8], 0.0, 1.0)

        records.append(
            {
                "query_id": 1000 + q_idx,
                "query": f"wireless headphones {q_idx}",
                "slice": "head" if q_idx % 2 == 0 else "complex",
                "truth": truth,
                "product_ids": pids,
                "dense_x": dense_x,
                "candidates": cands,
                "baselines": {
                    "rrf": rrf,
                    "dense": dense_x[:, 1].astype(np.float32),
                    "l2_v0_rel": l2_v0.astype(np.float32),
                    "l2_v0_fused": l2_v0.astype(np.float32),
                    "onnx_rel": onnx_rel.astype(np.float32),
                    "onnx_full": onnx_full.astype(np.float32),
                    "pctr": dense_x[:, 10].astype(np.float32),
                    "pcvr": dense_x[:, 11].astype(np.float32),
                },
            }
        )
    with path.open("wb") as f:
        pickle.dump(records, f)
    return path


def test_default_heuristic_ranker_passes_gates() -> None:
    res = run_all_gates(DEFAULT_TARGET)
    assert res["passed"] is True
    assert res["static_ok"] is True
    assert res["runtime_ok"] is True
    assert res["runtime"]["p95_ms"] < 3.0


def test_static_gate_rejects_ml_imports_and_asins(tmp_path: Path) -> None:
    bad_import = tmp_path / "bad_import.py"
    bad_import.write_text(
        "import torch\nimport numpy as np\ndef score_candidates(query, dense_x, candidates):\n    return np.zeros(len(candidates), dtype=np.float32)\n",
        encoding="utf-8",
    )
    ok, errs = check_static_gate(bad_import)
    assert not ok
    assert any("Disallowed import" in e for e in errs)

    bad_asin = tmp_path / "bad_asin.py"
    bad_asin.write_text(
        "import numpy as np\nCHEAT = {'B08N5WRWNW': 1.0}\ndef score_candidates(query, dense_x, candidates):\n    return np.zeros(len(candidates), dtype=np.float32)\n",
        encoding="utf-8",
    )
    ok2, errs2 = check_static_gate(bad_asin)
    assert not ok2
    assert any("Hardcoded product IDs" in e for e in errs2)


def test_evaluate_and_error_slicer_end_to_end(tmp_path: Path) -> None:
    fit_path = _make_mock_snapshot(tmp_path / "fit.pkl")
    dev_path = _make_mock_snapshot(tmp_path / "dev.pkl")

    res = evaluate_snapshot(fit_path, code_path=DEFAULT_TARGET)
    assert res["queries"] == 8
    assert set(res["methods"].keys()) == {"rrf", "dense", "l2_v0", "onnx_full", "onnx_rel", "hl"}
    assert 0.0 <= res["methods"]["hl"]["ndcg10"] <= 1.0
    assert 0.0 <= res["methods"]["hl"]["gp_ndcg10"] <= 1.0
    assert "hl - onnx_rel" in res["paired_bootstrap"]

    report = build_error_report(fit_path, code_path=DEFAULT_TARGET, top_k=3)
    assert "Worst-3 Queries on `fit`" in report

    # Leakage guard must refuse dev.pkl
    with pytest.raises(ValueError, match="Leakage guard"):
        build_error_report(dev_path, code_path=DEFAULT_TARGET, top_k=3)


def test_scorer_lite_fallback_uses_hl_v3_and_adapts_hydrated_candidates(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace

    from omnirec.engine.heuristic_ranker import score_candidates
    from omnirec.engine.scorer import ONNXBatchScorer
    from omnirec.infra.chaos import ChaosController
    from omnirec.infra.circuit_breaker import CircuitBreaker

    # Point to an empty models_dir so ONNX sessions are None and fallback triggers
    scorer = ONNXBatchScorer(
        models_dir=tmp_path,
        onnx_breaker=CircuitBreaker("onnx_test"),
        chaos=ChaosController(),
    )

    query = "sony wireless headphones without mic"
    dense_x = np.full((3, 18), 0.5, dtype=np.float32)
    dense_x[:, 0] = [2.5, 2.5, 2.5]  # equal bm25
    dense_x[:, 1] = [0.80, 0.80, 0.80]  # equal dense cosine
    dense_x[:, 2] = [0.60, 0.60, 0.60]  # equal overlap

    flat_cands = [
        {"title": "Sony Wireless Headphones Studio Edition", "brand": "sony", "rrf_score": 0.02, "recall_sources": ["bm25", "dense"]},
        {"title": "Replacement Case Cover Compatible with Sony Headphones", "brand": "generic", "rrf_score": 0.02, "recall_sources": ["bm25", "dense"]},
        {"title": "Wireless Headphones with Built-in Mic", "brand": "generic", "rrf_score": 0.02, "recall_sources": ["bm25", "dense"]},
    ]
    hydrated_cands = [
        {"product": SimpleNamespace(title=c["title"], brand=c["brand"]), "rrf_score": c["rrf_score"], "recall_sources": c["recall_sources"]}
        for c in flat_cands
    ]

    # 1. Flat candidates: preserves exact HL v3 ranking order & calibrates rel in (0, 1)
    rel_flat, pctr, pcvr, fused = scorer.score_lite_fallback(dense_x, query=query, candidates=flat_cands)
    raw_hl = score_candidates(query, dense_x, flat_cands)
    assert rel_flat.dtype == np.float32
    assert np.all((rel_flat > 0.0) & (rel_flat < 1.0))
    assert list(np.argsort(-rel_flat)) == list(np.argsort(-raw_hl))
    assert int(np.argmax(rel_flat)) == 0  # genuine Sony headphones beats accessory case & mic item

    # 2. Mixer-style hydrated candidates produce identical scores to flat candidates
    rel_hyd, _, _, fused_hyd = scorer.score_lite_fallback(dense_x, query=query, candidates=hydrated_cands)
    np.testing.assert_allclose(rel_hyd, rel_flat, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(fused_hyd, fused, rtol=1e-6, atol=1e-6)

    # 3. Legacy dense_x-only call remains backward-compatible
    rel_legacy, _, _, _ = scorer.score_lite_fallback(dense_x)
    assert rel_legacy.shape == (3,)
    assert np.all((rel_legacy >= 0.0) & (rel_legacy <= 1.0))

    # 4. Async score_batch fallback path routes through HL v3
    cand_emb = np.zeros((3, 8), dtype=np.float32)
    hist_emb = np.zeros((1, 4, 8), dtype=np.float32)
    hist_mask = np.zeros((1, 4), dtype=np.float32)
    rel_b, _, _, _, used_fb, reason = asyncio.run(
        scorer.score_batch(dense_x, cand_emb, hist_emb, hist_mask, query=query, candidates=hydrated_cands)
    )
    assert used_fb is True
    assert reason == "onnx_fallback:RuntimeError"
    np.testing.assert_allclose(rel_b, rel_flat, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    import sys
    import tempfile

    root = Path(__file__).resolve().parents[1]
    for p in (str(root / "src"), str(root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    test_default_heuristic_ranker_passes_gates()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_static_gate_rejects_ml_imports_and_asins(tmp)
        test_evaluate_and_error_slicer_end_to_end(tmp)
        test_scorer_lite_fallback_uses_hl_v3_and_adapts_hydrated_candidates(tmp)
    print("ALL_HEURISTIC_RANKER_TESTS_PASSED")

