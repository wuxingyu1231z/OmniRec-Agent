"""Error slicer strictly restricted to the `fit` split (zero dev/test leakage)."""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from eval.heuristic_ranker.evaluate import _given_pool_ndcg, _ndcg_mrr
from eval.heuristic_ranker.gate import DEFAULT_TARGET, load_ranker_module

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def build_error_report(
    fit_snapshot: Path,
    code_path: Path = DEFAULT_TARGET,
    top_k: int = 10,
    history: list[dict[str, Any]] | None = None,
) -> str:
    if fit_snapshot.stem != "fit":
        raise ValueError(f"Leakage guard: error slicing is ONLY allowed on fit.pkl, got {fit_snapshot.name}")

    with fit_snapshot.open("rb") as f:
        records: list[dict[str, Any]] = pickle.load(f)

    mod = load_ranker_module(code_path)
    score_fn = mod.score_candidates

    scored_cases: list[tuple[float, dict[str, Any], np.ndarray, float, float]] = []
    for rec in records:
        pids = rec["product_ids"]
        truth = rec["truth"]
        hl_scores = np.asarray(score_fn(rec["query"], rec["dense_x"], rec["candidates"]), dtype=np.float32).reshape(-1)
        order = np.argsort(-hl_scores, kind="stable")
        ranked = [pids[i] for i in order]
        hl_ndcg, _, _ = _ndcg_mrr(ranked, truth, k=10)
        hl_gp = _given_pool_ndcg(ranked, truth, k=10)

        onnx_order = np.argsort(-rec["baselines"]["onnx_rel"], kind="stable")
        onnx_ndcg, _, _ = _ndcg_mrr([pids[i] for i in onnx_order], truth, k=10)
        gap = onnx_ndcg - hl_ndcg
        scored_cases.append((gap, rec, hl_scores, hl_ndcg, hl_gp))

    # Prioritize queries where HL lags behind ONNX Relevance the most
    scored_cases.sort(key=lambda x: x[0], reverse=True)
    worst = scored_cases[:top_k]

    lines: list[str] = ["# Heuristic Ranker Fit-Split Error Diagnosis", ""]
    if history:
        lines.append("## Recent Evolution History (last 5 steps)")
        for h in history[-5:]:
            dev_m = (h.get("metrics") or {}).get("dev", {}).get("methods", {}).get("hl", {})
            lines.append(
                f"- step={h.get('step')} accepted={h.get('accepted')} "
                f"dev_ndcg10={dev_m.get('ndcg10')} dev_gp={dev_m.get('gp_ndcg10')} "
                f"proposal={h.get('proposal', '')[:120]}"
            )
        lines.append("")

    lines.append(f"## Worst-{top_k} Queries on `fit` (ranked by ONNX_Rel - HL NDCG@10 gap)")
    for idx, (gap, rec, hl_scores, hl_ndcg, hl_gp) in enumerate(worst, start=1):
        pids = rec["product_ids"]
        truth = rec["truth"]
        dense_x = rec["dense_x"]
        cands = rec["candidates"]
        order = np.argsort(-hl_scores, kind="stable")

        lines.append(
            f"\n### {idx}. Query: `{rec['query']}` (slice={rec['slice']}, "
            f"HL_NDCG@10={hl_ndcg:.4f}, HL_GP={hl_gp:.4f}, gap_vs_ONNX={gap:+.4f})"
        )
        lines.append("Top-5 ranked by current HL (look for false positives with gain=0 or unjudged=-1):")
        for rank_i, pos in enumerate(order[:5], start=1):
            c = cands[pos]
            g = truth.get(c["product_id"], -1)
            lines.append(
                f"  #{rank_i} [gain={g}] score={hl_scores[pos]:.4f} "
                f"bm25={dense_x[pos, 0]:.2f} dense={dense_x[pos, 1]:.3f} ov={dense_x[pos, 2]:.2f} "
                f"prec={dense_x[pos, 3]:.2f} brand_m={dense_x[pos, 4]:.0f} "
                f"cat={c['category']} brand={c['brand']} title={c['title'][:90]}"
            )

        missed = []
        for rank_i, pos in enumerate(order[10:], start=11):
            c = cands[pos]
            g = truth.get(c["product_id"], -1)
            if g >= 2:
                missed.append((g, rank_i, pos, c))
        missed.sort(key=lambda x: (-x[0], x[1]))
        if missed:
            lines.append("Missed high-relevance items (gain>=2 ranked outside Top-10):")
            for g, rank_i, pos, c in missed[:3]:
                lines.append(
                    f"  #{rank_i} [gain={g}] score={hl_scores[pos]:.4f} "
                    f"bm25={dense_x[pos, 0]:.2f} dense={dense_x[pos, 1]:.3f} ov={dense_x[pos, 2]:.2f} "
                    f"prec={dense_x[pos, 3]:.2f} brand_m={dense_x[pos, 4]:.0f} "
                    f"cat={c['category']} brand={c['brand']} title={c['title'][:90]}"
                )

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-snapshot", type=Path, default=PROJECT_ROOT / "data" / "week1" / "hl_snapshots" / "fit.pkl")
    parser.add_argument("--code", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()
    print(build_error_report(args.fit_snapshot, code_path=args.code, top_k=args.top_k))


if __name__ == "__main__":
    main()
