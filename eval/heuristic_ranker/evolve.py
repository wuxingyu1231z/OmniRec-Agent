"""Automated Heuristic Learning Evolution Loop for OmniRec-Agent.

Modes:
  - dry-run : Evaluates current code on fit/dev, runs gates, writes error diagnosis & LLM prompt
              to eval/heuristic_ranker/runs/next_prompt.md (zero API cost).
  - openai  : Calls an OpenAI-compatible Coding LLM for `steps` iterations with automatic
              gate checking, dev-set acceptance, checkpointing, and rollback.

Use `--final-test` ONLY once after freezing the final heuristic_ranker.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from eval.heuristic_ranker.evaluate import evaluate_snapshot
from eval.heuristic_ranker.gate import DEFAULT_TARGET, run_all_gates
from eval.heuristic_ranker.slice_errors import build_error_report

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = Path(__file__).resolve().parent / "runs"

SYSTEM_PROMPT = """You are a senior search ranking engineer running a Heuristic Learning loop.
Your goal is to improve `score_candidates(query, dense_x, candidates)` in pure Python + NumPy
to beat the neural/tree baseline (LightGBM + DIN-MMoE) on unseen e-commerce queries.

Hard rules:
1. Only import stdlib (`math`, `re`, `collections`, `typing`, `itertools`, `functools`) and `numpy`.
2. Keep effective non-empty non-comment lines <= 250 and batch-150 latency < 3.0 ms.
3. NEVER hardcode product IDs (ASINs) or specific query strings from the error diagnosis.
4. Focus on generalizable ranking mechanisms:
   - Query-level candidate pool normalization (z-score / rank / gap to top-1)
   - Accessory / compatibility / replacement penalties when query seeks a main product
   - Token coverage, exact phrase, model-number / digit matching, title noise penalty
   - Cross-checking category/brand consensus within top candidates
   - Non-linear interaction between BM25, BGE dense cosine, and title overlap
5. Return your response with:
   PROPOSAL: <one-line hypothesis>
   ```python
   <complete updated heuristic_ranker.py>
   ```
"""


def _build_user_prompt(current_code: str, diagnosis: str, fit_res: dict[str, Any], dev_res: dict[str, Any]) -> str:
    fit_m = fit_res["methods"]
    dev_m = dev_res["methods"]
    return (
        "## Current Aggregate Metrics (dev query details are strictly hidden)\n"
        f"- fit: HL_NDCG@10={fit_m['hl']['ndcg10']:.5f} (GP={fit_m['hl']['gp_ndcg10']:.5f}), "
        f"ONNX_Full={fit_m['onnx_full']['ndcg10']:.5f}, ONNX_Rel={fit_m['onnx_rel']['ndcg10']:.5f}\n"
        f"- dev: HL_NDCG@10={dev_m['hl']['ndcg10']:.5f} (GP={dev_m['hl']['gp_ndcg10']:.5f}), "
        f"ONNX_Full={dev_m['onnx_full']['ndcg10']:.5f}, ONNX_Rel={dev_m['onnx_rel']['ndcg10']:.5f}\n\n"
        f"## Current `heuristic_ranker.py`\n```python\n{current_code}\n```\n\n"
        f"{diagnosis}\n"
    )


def _call_openai(prompt: str, model: str) -> tuple[str, str]:
    from langchain_openai import ChatOpenAI

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Use --mode dry-run or set OPENAI_API_KEY.")
    llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=os.environ.get("OPENAI_BASE_URL") or None,
        temperature=0.2,
    )
    resp = llm.invoke([("system", SYSTEM_PROMPT), ("user", prompt)])
    content = str(resp.content)
    prop_m = re.search(r"PROPOSAL:\s*(.+)", content)
    proposal = prop_m.group(1).strip() if prop_m else "LLM candidate mutation"
    code_m = re.search(r"```python\s*(.*?)```", content, re.S)
    if not code_m:
        raise ValueError("LLM response did not contain a ```python ... ``` code block")
    return proposal, code_m.group(1).strip() + "\n"


def evaluate_proposal(target, current, proposal, fit, dev, best_ndcg, best_gp, min_delta):
    """Stage changes on the same filesystem. This protects publication, not code execution."""
    with TemporaryDirectory(dir=target.parent) as staging:
        candidate = Path(staging) / "candidate.py"
        candidate.write_text(proposal, encoding="utf-8")
        gate = run_all_gates(candidate)
        if not gate["passed"]:
            return gate, None, None, False
        fit_res = evaluate_snapshot(fit, code_path=candidate)
        dev_res = evaluate_snapshot(dev, code_path=candidate)
        metrics = dev_res["methods"]["hl"]
        accepted = (metrics["ndcg10"] >= best_ndcg + min_delta
                    and metrics["gp_ndcg10"] >= best_gp - 5e-4)
        if accepted:
            if target.read_text(encoding="utf-8") != current:
                raise RuntimeError("Ranker changed during evaluation. Refusing to overwrite it.")
            candidate.replace(target)
        return gate, fit_res, dev_res, accepted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, default=PROJECT_ROOT / "data" / "week1" / "hl_snapshots")
    parser.add_argument("--code", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--mode", choices=["dry-run", "openai"], default="dry-run")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--model", type=str, default=os.environ.get("OMNIREC_LLM_MODEL", "gpt-4o"))
    parser.add_argument("--min-delta", type=float, default=5e-4)
    parser.add_argument("--final-test", action="store_true", help="Run frozen one-time evaluation on test.pkl")
    args = parser.parse_args()

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if args.final_test:
        gate = run_all_gates(args.code)
        if not gate["passed"]:
            raise SystemExit(f"Gate failed before final test: {json.dumps(gate)}")
        test_res = evaluate_snapshot(args.snapshot_dir / "test.pkl", code_path=args.code)
        (RUNS_DIR / "final_test_report.json").write_text(json.dumps(test_res, indent=2), encoding="utf-8")
        print(json.dumps(test_res, indent=2))
        return

    fit_snap = args.snapshot_dir / "fit.pkl"
    dev_snap = args.snapshot_dir / "dev.pkl"
    best_code = args.code.read_text(encoding="utf-8")
    fit_res = evaluate_snapshot(fit_snap, code_path=args.code)
    dev_res = evaluate_snapshot(dev_snap, code_path=args.code)
    best_dev_ndcg = dev_res["methods"]["hl"]["ndcg10"]
    best_dev_gp = dev_res["methods"]["hl"]["gp_ndcg10"]

    if args.mode == "dry-run":
        gate = run_all_gates(args.code)
        diag = build_error_report(fit_snap, code_path=args.code, top_k=10)
        prompt = _build_user_prompt(best_code, diag, fit_res, dev_res)
        (RUNS_DIR / "next_prompt.md").write_text(SYSTEM_PROMPT + "\n\n" + prompt, encoding="utf-8")
        print(json.dumps({"gate": gate, "fit": fit_res["methods"], "dev": dev_res["methods"]}, indent=2))
        print(f"\nSaved next-step prompt to {RUNS_DIR / 'next_prompt.md'}")
        return

    history: list[dict[str, Any]] = []
    hist_file = RUNS_DIR / "history.jsonl"
    for step in range(1, args.steps + 1):
        diag = build_error_report(fit_snap, code_path=args.code, top_k=10, history=history)
        prompt = _build_user_prompt(best_code, diag, fit_res, dev_res)
        proposal, new_code = _call_openai(prompt, model=args.model)

        gate, cand_fit, cand_dev, accepted = evaluate_proposal(
            args.code, best_code, new_code, fit_snap, dev_snap, best_dev_ndcg, best_dev_gp, args.min_delta
        )
        if not gate["passed"]:
            rec = {"step": step, "accepted": False, "status": "gate_failed", "gate": gate, "proposal": proposal}
            history.append(rec)
            with hist_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[step {step}] REJECTED by gate: {proposal}")
            continue

        dev_ndcg = cand_dev["methods"]["hl"]["ndcg10"]
        dev_gp = cand_dev["methods"]["hl"]["gp_ndcg10"]

        if accepted:
            best_code = new_code
            fit_res, dev_res = cand_fit, cand_dev
            best_dev_ndcg, best_dev_gp = dev_ndcg, dev_gp
            (RUNS_DIR / f"step_{step:02d}_accepted.py").write_text(best_code, encoding="utf-8")
            print(f"[step {step}] ACCEPTED dev_ndcg10={dev_ndcg:.5f} dev_gp={dev_gp:.5f} | {proposal}")
        else:
            print(f"[step {step}] REJECTED dev_ndcg10={dev_ndcg:.5f} (best={best_dev_ndcg:.5f}) | {proposal}")

        rec = {
            "step": step,
            "accepted": accepted,
            "proposal": proposal,
            "gate": gate,
            "metrics": {"fit": cand_fit["methods"]["hl"], "dev": cand_dev["methods"]["hl"]},
        }
        history.append(rec)
        with hist_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
