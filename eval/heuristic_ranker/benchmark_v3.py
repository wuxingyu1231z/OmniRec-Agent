"""Check scoring parity and interleaved CPU timing against the frozen HL v3 implementation."""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from eval.heuristic_ranker.gate import load_ranker_module, run_all_gates


def compare(rows, frozen, current):
    durations = {"frozen": [], "current": []}
    functions = [("frozen", frozen), ("current", current)]
    count = 0
    for i, row in enumerate(rows):
        args = row["query"], row["dense_x"], row["candidates"]
        scores = {}
        for name, fn in functions[::(-1 if i % 2 else 1)]:
            start = time.perf_counter()
            scores[name] = fn(*args)
            durations[name].append((time.perf_counter() - start) * 1000)
        np.testing.assert_array_equal(scores["frozen"], scores["current"])
        count += len(scores["frozen"])
    timing = {k: dict(p50_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)))
              for k, v in durations.items()}
    return dict(queries=len(rows), identical_scores=count, **timing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev", type=Path, default=Path("data/week1/hl_snapshots/dev.pkl"))
    parser.add_argument("--test", type=Path, default=Path("data/week2/hl_snapshots/test.pkl"))
    parser.add_argument("--output", type=Path, default=Path("eval/reports/week2/parity.json"))
    args = parser.parse_args()
    gate = run_all_gates()
    if not gate["passed"]:
        raise SystemExit(gate)
    frozen = load_ranker_module(Path(__file__).parent / "runs/v3_frozen.py").score_candidates
    current = load_ranker_module().score_candidates
    report = {"gate": gate}
    for split in ("dev", "test"):
        with getattr(args, split).open("rb") as handle:
            report[split] = compare(pickle.load(handle), frozen, current)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)
