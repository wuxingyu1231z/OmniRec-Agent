"""Static AST compliance gate & runtime latency/validity gate for heuristic_ranker.py."""
from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TARGET = PROJECT_ROOT / "src" / "omnirec" / "engine" / "heuristic_ranker.py"

ALLOWED_IMPORTS = {
    "__future__",
    "math",
    "re",
    "collections",
    "itertools",
    "functools",
    "typing",
    "numpy",
}
FORBIDDEN_CALLS = {"open", "eval", "exec", "__import__", "compile"}
ASIN_RE = re.compile(r"\bB0[A-Z0-9]{8}\b")


def check_static_gate(
    code_path: Path = DEFAULT_TARGET,
    max_loc: int = 250,
    max_literal_container_size: int = 80,
) -> tuple[bool, list[str]]:
    errors: list[str] = []
    source = code_path.read_text(encoding="utf-8")

    # 1. Line count (non-empty, non-comment)
    effective_lines = [
        ln for ln in source.splitlines() if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(effective_lines) > max_loc:
        errors.append(f"Effective LOC {len(effective_lines)} exceeds limit {max_loc}")

    # 2. Hardcoded ASIN check
    asins = ASIN_RE.findall(source)
    if asins:
        errors.append(f"Hardcoded product IDs detected: {asins[:5]}")

    # 3. AST inspection
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc}"]

    has_entrypoint = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "score_candidates":
            has_entrypoint = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in ALLOWED_IMPORTS:
                    errors.append(f"Disallowed import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in ALLOWED_IMPORTS:
                errors.append(f"Disallowed import from: {node.module}")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in FORBIDDEN_CALLS:
                errors.append(f"Forbidden builtin call: {node.func.id}")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)) and len(node.elts) > max_literal_container_size:
            errors.append(f"Oversized literal container ({len(node.elts)} > {max_literal_container_size})")
        elif isinstance(node, ast.Dict) and len(node.keys) > max_literal_container_size:
            errors.append(f"Oversized literal dict ({len(node.keys)} > {max_literal_container_size})")

    if not has_entrypoint:
        errors.append("Missing required function `score_candidates(query, dense_x, candidates)`")

    return len(errors) == 0, errors


def load_ranker_module(code_path: Path = DEFAULT_TARGET) -> Any:
    spec = importlib.util.spec_from_file_location("heuristic_ranker_candidate", code_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {code_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_runtime_gate(
    code_path: Path = DEFAULT_TARGET,
    max_p95_ms: float = 3.0,
    batch_size: int = 150,
    iters: int = 40,
) -> tuple[bool, dict[str, Any]]:
    mod = load_ranker_module(code_path)
    fn = mod.score_candidates

    rng = np.random.default_rng(7)
    dense_x = rng.uniform(0.0, 1.0, size=(batch_size, 18)).astype(np.float32)
    cands = [
        {
            "product_id": f"P{i:04d}",
            "title": f"Wireless Bluetooth Noise Cancelling Headphones Model {i}",
            "brand": "sony" if i % 3 == 0 else "generic",
            "category": "audio",
            "color": "black" if i % 2 == 0 else "blue",
            "price": float(20.0 + i),
            "rating": 4.3,
            "review_count": 120 + i,
            "bm25_score": float(dense_x[i, 0] * 4.0),
            "dense_score": float(dense_x[i, 1]),
            "rrf_score": 0.02,
            "recall_sources": ["bm25", "dense"],
        }
        for i in range(batch_size)
    ]

    # Empty check
    empty_out = fn("headphones", np.zeros((0, 18), dtype=np.float32), [])
    if not isinstance(empty_out, np.ndarray) or empty_out.shape != (0,):
        return False, {"error": f"Invalid empty output: {type(empty_out)} shape={getattr(empty_out, 'shape', None)}"}

    # Validity & determinism check
    out1 = fn("wireless headphones", dense_x, cands)
    out2 = fn("wireless headphones", dense_x, cands)
    if not isinstance(out1, np.ndarray) or out1.ndim != 1 or len(out1) != batch_size:
        return False, {"error": f"Invalid shape: expected ({batch_size},), got {getattr(out1, 'shape', None)}"}
    if not np.all(np.isfinite(out1)):
        return False, {"error": "Output contains NaN or Inf"}
    if not np.allclose(out1, out2):
        return False, {"error": "Non-deterministic output detected"}

    # Latency benchmark
    times_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn("wireless headphones", dense_x, cands)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    p95_ms = float(np.percentile(times_ms, 95))
    avg_ms = float(np.mean(times_ms))
    ok = p95_ms <= max_p95_ms
    return ok, {"p95_ms": round(p95_ms, 4), "avg_ms": round(avg_ms, 4), "max_p95_ms": max_p95_ms}


def run_all_gates(code_path: Path = DEFAULT_TARGET, max_loc: int = 250, max_p95_ms: float = 3.0) -> dict[str, Any]:
    static_ok, static_errors = check_static_gate(code_path, max_loc=max_loc)
    if not static_ok:
        return {"passed": False, "static_ok": False, "static_errors": static_errors, "runtime": None}
    runtime_ok, runtime_info = check_runtime_gate(code_path, max_p95_ms=max_p95_ms)
    return {
        "passed": static_ok and runtime_ok,
        "static_ok": static_ok,
        "static_errors": static_errors,
        "runtime_ok": runtime_ok,
        "runtime": runtime_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=DEFAULT_TARGET)
    parser.add_argument("--max-loc", type=int, default=250)
    parser.add_argument("--max-p95-ms", type=float, default=3.0)
    args = parser.parse_args()
    res = run_all_gates(args.code, max_loc=args.max_loc, max_p95_ms=args.max_p95_ms)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
