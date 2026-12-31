"""Select a reranking policy on dev, then compare locked policies on an isolated ESCI split."""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval.heuristic_ranker.evaluate import _given_pool_ndcg, _ndcg_mrr, paired_bootstrap
from offline.train_neural_search import dense_eval, read_splits
from omnirec.app_state import create_runtime
from omnirec.engine.heuristic_ranker import score_candidates
from omnirec.engine.neural import SearchEncoder, local_bge
from omnirec.engine.scorer import ONNXBatchScorer, _sigmoid

DEPTHS = (20, 50)
GRID = [(0, 0.0)] + [(k, alpha) for k in DEPTHS for alpha in (0.1, 0.2, 0.4, 0.6, 1.0)]
METRICS = ("ndcg10", "mrr10", "judged10", "pool_ndcg10")


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def verify_holdout(test, previous):
    def texts(df):
        return set(df["query"].str.casefold().str.split().str.join(" "))
    if set(test.query_id) & set(previous.query_id) or texts(test) & texts(previous):
        raise ValueError("Overlapping test IDs or normalized text")


def snapshots(base, split, expected):
    with (base / f"hl_snapshots/{split}.pkl").open("rb") as f:
        rows = pickle.load(f)
    if len(rows) != expected.query_id.nunique() or {r["query_id"] for r in rows} != set(expected.query_id):
        raise ValueError(f"Incorrect snapshot membership for {split}")
    labels = {qid: (g["query"].iloc[0], dict(zip(g.product_id, g.esci_gain)))
              for qid, g in expected.groupby("query_id")}
    for r in rows:
        ids = r["product_ids"]
        if (not ids or len(ids) != len(set(ids)) or ids != [c["product_id"] for c in r["candidates"]]
                or labels[r["query_id"]] != (r["query"], r["truth"])):
            raise ValueError("Stale or inconsistent candidate snapshot")
    return rows


def sorted_ids(scores):
    return np.argsort(-scores, kind="stable")


def raw(row):
    return score_candidates(row["query"], row["dense_x"], row["candidates"])


def rerank(hl, logits, depth, alpha):
    """Logits correspond to the HL head in descending HL order. Keep the entire tail."""
    order = sorted_ids(hl)
    if not alpha:
        return order
    k = min(depth, len(order))
    if k <= 0 or k > len(logits) or not 0 < alpha <= 1:
        raise ValueError("Invalid cross-encoder policy or missing scores")

    def z(x):
        return (x - x.mean()) / max(float(x.std()), 1e-6)

    scores = (1 - alpha) * z(hl[order[:k]]) + alpha * z(logits[:k])
    if not np.isfinite(scores).all():
        raise ValueError("Invalid reranking scores")
    order[:k] = order[:k][sorted_ids(scores)]
    return order


def cross_scores(model, rows, scores):
    queries, titles, sizes = [], [], []
    for row, hl in zip(rows, scores, strict=True):
        indices = sorted_ids(hl)[:max(DEPTHS)]
        queries.extend([row["query"]] * len(indices))
        titles.extend(row["candidates"][i]["title"] for i in indices)
        sizes.append(len(indices))
    return np.split(model.predict(queries, titles), np.cumsum(sizes)[:-1])


def metrics(row, order):
    pids = [row["product_ids"][j] for j in order]
    truth = row["truth"]
    return (*_ndcg_mrr(pids, truth), _given_pool_ndcg(pids, truth))


def select(model, dev):
    scores = [raw(r) for r in dev]
    logits = cross_scores(model, dev, scores)
    grid = []
    for k, alpha in GRID:
        values = [metrics(r, rerank(s, l, k, alpha)) for r, s, l in zip(dev, scores, logits)]
        grid.append(dict(depth=k, alpha=alpha, **dict(zip(METRICS, np.mean(values, axis=0)))))
    return dict(dev_queries=len(dev), criterion="max dev ndcg10, then smaller depth and alpha",
                selected=max(grid, key=lambda p: p["ndcg10"]), grid=grid)


def timings(values):
    return dict(n=len(values), p50_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)))


def profile(model, rows, scores):
    result = {}
    for depth in DEPTHS:
        times = []
        for row, hl in list(zip(rows, scores))[:55]:
            titles = [row["candidates"][j]["title"] for j in sorted_ids(hl)[:depth]]
            t = time.perf_counter()
            logits = model.predict([row["query"]] * len(titles), titles)
            rerank(hl, logits, depth, 0.2)
            times.append((time.perf_counter() - t) * 1000)
        result[f"cross_top{depth}_increment"] = timings(times[5:])
    return result


def rank_eval(base, model, rows, chosen):
    rt = create_runtime()
    cfg = rt.settings.ranking
    scorer = ONNXBatchScorer(base / "models", rt.breakers["onnx_ranker"], rt.chaos,
                             cfg.lgbm_weight, cfg.ctr_weight, cfg.cvr_weight)
    scores, l2, hl_times, l2_times = [], [], [], []
    for r in rows:
        t = time.perf_counter()
        hl = raw(r)
        hl_times.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        rel, _, _, full = scorer.score_lite_fallback(r["dense_x"], r["query"], r["candidates"])
        l2_times.append((time.perf_counter() - t) * 1000)
        np.testing.assert_allclose(rel, _sigmoid(hl), atol=1e-6)
        scores.append(hl)
        l2.append(full)
    logits = cross_scores(model, rows, scores)
    changes, results = 0, {}
    for row, hl, full, logit in zip(rows, scores, l2, logits, strict=True):
        orders = {m: sorted_ids(row["baselines"][m])
                  for m in ("rrf", "onnx_rel", "onnx_full", "l2_v0_fused")}
        orders.update(hl=sorted_ids(hl), l2_hl=sorted_ids(full),
                      selected=rerank(hl, logit, chosen["depth"], chosen["alpha"]))
        for k in DEPTHS:
            orders[f"cross_{k}"] = rerank(hl, logit, k, 1)
            orders[f"blend_{k}"] = rerank(hl, logit, k, 0.2)
        changes += int(set(orders["hl"][:10]) != set(orders["l2_hl"][:10]))
        for method, order in orders.items():
            results.setdefault(method, []).append(metrics(row, order))
    latency = dict(hl=timings(hl_times), l2_hl=timings(l2_times), **profile(model, rows, scores))
    return {m: np.asarray(v) for m, v in results.items()}, latency, changes

def run(args):
    source, base, out = args.source, args.target, args.report
    weights = base / "neural"
    out.mkdir(exist_ok=True, parents=True)
    backbone = args.backbone or local_bge(Path("data/raw_hf"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    fit, dev = read_splits(source)
    training = json.loads((weights / "training.json").read_text())
    if training["backbone"] != backbone.name or "cross" not in training:
        raise ValueError("Missing training run or mismatched backbone")
    cross = SearchEncoder.from_delta(backbone, weights / "cross.pt", device)
    policy = select(cross, snapshots(source, "dev", dev))
    options = {"base": training["base_recall50"]}
    for m in ("random", "hard", "mixed"):
        log = training[m]
        options[m] = log["epochs"][log["selected_epoch"] - 1]["dev"]
    policy.update(dev_recall50=options, dense_selected=max(options, key=options.get))
    save(out / "policy.json", policy)
    print("Dev selection", policy["selected"], policy["dense_selected"], flush=True)
    shutil.copyfile(weights / "training.json", out / "training.json")

    test = pd.read_parquet(base / "processed/examples_test.parquet")
    previous = [fit, dev] + [pd.read_parquet(d / "processed/examples_test.parquet")
                             for d in (source.parent, source)]
    verify_holdout(test, pd.concat(previous))
    rows = snapshots(base, "test", test)
    ranking, times, changes = rank_eval(base, cross, rows, policy["selected"])
    del cross
    pids = json.loads((base / "indices/product_id_order.json").read_text())
    matrix = torch.from_numpy(np.load(base / "indices/product_embeddings.npy")).to(device)
    if len(pids) != len(matrix) or not set(test.product_id).issubset(pids):
        raise ValueError("Missing test products")
    dense = {}
    for method in options:
        model = (SearchEncoder(backbone, False).to(device) if method == "base"
                 else SearchEncoder.from_delta(backbone, weights / f"{method}.pt", device))
        dense[method] = dense_eval(model, rows, matrix, pids)

    def summarize(values, keys):
        return {m: dict(zip(keys, v.mean(axis=0))) for m, v in values.items()}

    report = dict(dataset=json.loads((base / "processed/dataset_meta.json").read_text()),
                  device=torch.cuda.get_device_name() if device == "cuda" else device,
                  candidates=sum(len(r["product_ids"]) for r in rows), top10_sets_changed=changes,
                  ranking=summarize(ranking, METRICS), dense=summarize(dense, ("recall50", *METRICS[:3])),
                  latency=times, paired={})
    for a, b in [("hl", "onnx_rel"), ("hl", "onnx_full"), ("l2_hl", "l2_v0_fused"),
                 ("l2_hl", "hl"), ("l2_hl", "onnx_full"), ("selected", "hl"),
                 ("cross_20", "hl"), ("cross_50", "hl"), ("blend_20", "hl"), ("blend_50", "hl")]:
        report["paired"][f"{a}-{b}"] = {METRICS[i]: paired_bootstrap(ranking[a][:, i] - ranking[b][:, i])
                                         for i in (0, 3)}
    for a, b in [("random", "base"), ("hard", "base"), ("hard", "random"), ("mixed", "base")]:
        report["paired"][f"{a}-{b}"] = {"recall50": paired_bootstrap(dense[a][:, 0] - dense[b][:, 0])}
    save(out / "results.json", report)
    with (out / "queries.jsonl").open("w", encoding="utf-8") as f:
        for i, row in enumerate(rows):
            values = dict(query_id=row["query_id"], pool=len(row["product_ids"]),
                          ndcg10={m: round(float(v[i, 0]), 7) for m, v in ranking.items()},
                          recall50={m: round(float(v[i, 0]), 7) for m, v in dense.items()})
            f.write(json.dumps(values, allow_nan=False) + "\n")
    print("Saved", out / "results.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/week1"))
    parser.add_argument("--target", type=Path, default=Path("data/week2"))
    parser.add_argument("--report", type=Path, default=Path("eval/reports/week2"))
    parser.add_argument("--backbone", type=Path)
    run(parser.parse_args())
