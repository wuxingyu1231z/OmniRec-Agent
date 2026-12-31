"""Fit-only mining, controlled query-tower ablations and pairwise cross-encoder training."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from eval.heuristic_ranker.evaluate import _ndcg_mrr
from offline.feature_engineering import tokenize
from omnirec.engine.neural import SearchEncoder, local_bge


def read_splits(base):
    train = pd.read_parquet(base / "processed/examples_train.parquet")
    ids = json.loads((base / "models/splits.json").read_text())
    fit, dev = set(ids["fit"]), set(ids["dev"])
    if (not fit or not dev or fit & dev or fit | dev != set(train.query_id)
            or (fit | dev) & set(ids["test"])):
        raise ValueError("Invalid query split")
    frames = [train[train.query_id.isin(s)].sort_values(["query_id", "product_id"]) for s in (fit, dev)]
    fit_text, dev_text = [set(df["query"].str.casefold().str.split().str.join(" ")) for df in frames]
    if fit_text & dev_text:
        raise ValueError("Overlapping normalized fit/dev queries")
    return frames


def graded_pairs(gains, lexical, dense, rng):
    """Matched triples use E positives and same-query I negatives. Neither S nor C is a negative."""
    positive, negative = np.flatnonzero(gains == 3), np.flatnonzero(gains == 0)
    if not len(positive) or not len(negative):
        return []

    def rank(x):
        return np.argsort(np.argsort(-x, kind="stable"), kind="stable") + 1

    hardness = 1 / (10 + rank(lexical)) + 1 / (10 + rank(dense))
    ordered = negative[np.argsort(-hardness[negative], kind="stable")]
    return [(int(p), int(rng.choice(negative)), int(ordered[0]))
            for p in rng.permutation(positive)[:4]]


def mine(base, train, model, embeddings, pid_index, seed):
    with (base / "indices/bm25_index.pkl").open("rb") as f:
        bundle = pickle.load(f)
    mapping = {pid: i for i, pid in enumerate(bundle["product_ids"])}
    rng = np.random.default_rng(seed)
    groups = list(train.groupby("query_id"))
    query_vecs = model.predict([g["query"].iloc[0] for _, g in groups])
    pairs = []
    for (qid, group), vec in zip(groups, query_vecs):
        q = group["query"].iloc[0]
        ids = group.product_id.tolist()
        lex = np.array(bundle["bm25"].get_batch_scores(tokenize(q), [mapping[p] for p in ids]))
        dense = embeddings[[pid_index[p] for p in ids]] @ vec
        for pos, rand, hard in graded_pairs(group.esci_gain.to_numpy(), lex, dense, rng):
            pairs.append(dict(query_id=int(qid), query=q, pos=ids[pos], random=ids[rand], hard=ids[hard],
                              random_cos=float(dense[rand]), hard_cos=float(dense[hard]),
                              random_bm25=float(lex[rand]), hard_bm25=float(lex[hard])))
    if not pairs:
        raise ValueError("No judged E/I pairs in fit")
    return pd.DataFrame(pairs)


def dense_eval(model, records, matrix, pids):
    """Full catalog, exact inner product, same precision for the base and both query towers."""
    vectors = model.predict([r["query"] for r in records])
    values = []
    with torch.inference_mode():
        for i in range(0, len(vectors), 128):
            sims = torch.from_numpy(vectors[i:i+128]).to(matrix.device) @ matrix.T
            for offset, order in enumerate(sims.topk(min(50, len(pids))).indices.cpu().tolist()):
                truth = records[i + offset]["truth"]
                ids = [pids[j] for j in order]
                positives = {p for p, g in truth.items() if g >= 2}
                recall = len(positives.intersection(ids)) / max(len(positives), 1)
                values.append([recall, *_ndcg_mrr(ids, truth)])
    return np.array(values)


def cross_rows(frame, titles, seed, size=6):
    """Grade-stratified samples from judged items, with no duplicate items in a batch group."""
    rng = np.random.default_rng(seed)
    groups = []
    for _, g in frame.groupby("query_id"):
        if len(g) < size or g.esci_gain.nunique() < 2:
            continue
        y = g.esci_gain.to_numpy()
        selected = [int(rng.choice(np.flatnonzero(y == level))) for level in np.unique(y)]
        other = np.setdiff1d(np.arange(len(g)), selected)
        selected.extend(rng.choice(other, size=size - len(selected), replace=False).tolist())
        groups.append([(g["query"].iloc[0], titles[g.product_id.iloc[i]], int(y[i])) for i in selected])
    return groups


def pair_loss(logits, grades):
    weight = (2.0 ** grades).unsqueeze(2) - (2.0 ** grades).unsqueeze(1)
    weight = weight.clamp_min(0)
    losses = F.softplus(logits.unsqueeze(1) - logits.unsqueeze(2))
    return ((losses * weight).sum((1, 2)) / weight.sum((1, 2)).clamp_min(1)).mean()


def dev_cross(model, dev, titles):
    scores = model.predict(dev["query"].tolist(), [titles[p] for p in dev.product_id])
    values = []
    for _, g in dev.assign(score=scores).groupby("query_id"):
        truth = dict(zip(g.product_id, g.esci_gain.tolist()))
        ranked = g.sort_values("score", ascending=False, kind="stable").product_id.tolist()
        values.append(_ndcg_mrr(ranked, truth)[0])
    return float(np.mean(values))


def train_model(model, batches, objective, validate, path, epochs, lr, seed):
    params = [{"params": [p for p in model.bert.parameters() if p.requires_grad], "lr": lr}]
    if model.head is not None:
        params.append({"params": model.head.parameters(), "lr": 5e-4})
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    best, curve = -np.inf, []
    for epoch in range(epochs):
        t0 = time.perf_counter()
        torch.manual_seed(seed + epoch)
        model.train()
        losses = []
        for batch in batches(epoch):
            opt.zero_grad(set_to_none=True)
            loss = objective(model, batch)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
        score = validate(model)
        if score > best:
            model.save_delta(path)
            best = score
        curve.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), dev=score,
                          seconds=round(time.perf_counter() - t0, 2)))
        print(path.name, curve[-1], flush=True)
    return {"epochs": curve, "selected_epoch": int(np.argmax([r["dev"] for r in curve])) + 1}

def mixed_loss(vectors, documents, hard, excluded, has_hard, teacher):
    """One positive per query. Mask known non-I collisions and anchor the original embedding."""
    cross = (vectors @ documents.T).masked_fill(excluded, -torch.inf)
    explicit = (vectors * hard).sum(-1).masked_fill(~has_hard, -torch.inf)
    labels = torch.arange(len(vectors), device=vectors.device)
    logits = torch.cat([cross, explicit[:, None]], dim=1) / 0.03
    return F.cross_entropy(logits, labels) + 2 * (1 - (vectors * teacher).sum(-1)).mean()


def train_mixed(model, fit, pairs, matrix, pid_index, records, pids, args):
    """Counter query drift from training exclusively against high-scoring I items."""
    groups = []
    hard_ids = dict(zip(pairs.query_id, pairs.hard))
    for qid, g in fit.groupby("query_id"):
        positive = [pid_index[p] for p in g[g.esci_gain == 3].product_id]
        if positive:
            exclude = {pid_index[p] for p in g[g.esci_gain > 0].product_id}
            groups.append((g["query"].iloc[0], positive, exclude, pid_index.get(hard_ids.get(qid), -1)))
    queries = [g[0] for g in groups]
    tokens = model.tokenize(queries)
    teacher = torch.from_numpy(model.predict(queries)).to(model.device)

    def batches(epoch):
        rng = np.random.default_rng(args.seed + epoch)
        for ix in np.array_split(rng.permutation(len(groups)), int(np.ceil(len(groups) / 64))):
            pos = [int(rng.choice(groups[i][1])) for i in ix]
            hard = [groups[i][3] for i in ix]
            mask = np.array([[p in groups[i][2] for p in pos] for i in ix])
            np.fill_diagonal(mask, False)
            yield ix, pos, hard, mask

    def objective(net, batch):
        ix, pos, hard, mask = batch
        vec = net({k: v[ix].to(net.device) for k, v in tokens.items()})
        return mixed_loss(vec, matrix[pos], matrix[hard], torch.as_tensor(mask, device=net.device),
                          torch.tensor(hard, device=net.device) >= 0, teacher[ix])

    result = train_model(model, batches, objective,
                         lambda net: float(dense_eval(net, records, matrix, pids)[:, 0].mean()),
                         args.out / "mixed.pt", args.epochs, 1e-5, args.seed)
    return dict(queries=len(groups), **result)


def run(args):
    base, out, seed = args.source, args.out, args.seed
    backbone = args.backbone or local_bge(Path("data/raw_hf"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(exist_ok=True, parents=True)
    fit, dev = read_splits(base)
    pids = json.loads((base / "indices/product_id_order.json").read_text())
    pid_index = {p: i for i, p in enumerate(pids)}
    emb = np.load(base / "indices/product_embeddings.npy")
    matrix = torch.from_numpy(emb).to(device)
    titles = pd.read_parquet(base / "processed/products.parquet", columns=["product_id", "title"])
    titles = dict(zip(titles.product_id, titles.title))
    records = [dict(query=g["query"].iloc[0], truth=dict(zip(g.product_id, g.esci_gain.tolist())))
               for _, g in dev.groupby("query_id")]
    torch.manual_seed(seed)
    model = SearchEncoder(backbone, False).to(device)
    report = dict(backbone=backbone.name, device=device, seed=seed, fit=fit.query_id.nunique(),
                  dev=len(records), dev_metrics={"query": "dense Recall@50", "cross": "judged NDCG@10"})
    report["base_recall50"] = float(dense_eval(model, records, matrix, pids)[:, 0].mean())
    print("base", report, flush=True)
    pairs = mine(base, fit, model, emb, pid_index, seed)
    pairs.to_parquet(out / "triples.parquet", index=False)
    report["mining"] = dict(pairs=len(pairs), queries=pairs.query_id.nunique(),
                            different=int((pairs.random != pairs.hard).sum()),
                            **pairs.select_dtypes("number").drop(columns="query_id").mean().to_dict())
    print("mining", report["mining"], flush=True)
    tokens = model.tokenize(pairs["query"].tolist())

    def batches(epoch):
        return np.array_split(np.random.default_rng(seed + epoch).permutation(len(pairs)),
                              int(np.ceil(len(pairs) / 64)))

    for name in ("random", "hard"):
        torch.manual_seed(seed)
        model = SearchEncoder(backbone, False).to(device)
        difference = torch.from_numpy(emb[[pid_index[p] for p in pairs.pos]] -
                                      emb[[pid_index[p] for p in pairs[name]]]).to(device)

        def objective(net, ix):
            vec = net({k: v[ix].to(device) for k, v in tokens.items()})
            return F.softplus(-(vec * difference[ix]).sum(-1) / 0.03).mean()
        report[name] = train_model(model, batches, objective,
                                   lambda net: float(dense_eval(net, records, matrix, pids)[:, 0].mean()),
                                   out / f"{name}.pt", args.epochs, 1e-5, seed)
        (out / "training.json").write_text(json.dumps(report, indent=2))
    torch.manual_seed(seed)
    model = SearchEncoder(backbone, False).to(device)
    report["mixed"] = train_mixed(model, fit, pairs, matrix, pid_index, records, pids, args)
    del model, matrix
    torch.manual_seed(seed)
    model = SearchEncoder(backbone, True).to(device)

    def grouped(epoch):
        samples = cross_rows(fit, titles, seed + epoch)
        np.random.default_rng(seed + epoch).shuffle(samples)
        for start in range(0, len(samples), 12):
            yield samples[start:start+12]

    def cross_objective(net, groups):
        q, t, y = zip(*(item for group in groups for item in group))
        inputs = net.tokenize(list(q), list(t))
        logits = net({k: v.to(device) for k, v in inputs.items()}).reshape(len(groups), -1)
        return pair_loss(logits, torch.tensor(y, device=device).reshape_as(logits))

    report["cross_groups"] = len(cross_rows(fit, titles, seed))
    report["cross"] = train_model(model, grouped, cross_objective, lambda net: dev_cross(net, dev, titles),
                                  out / "cross.pt", args.epochs, 2e-5, seed)
    (out / "training.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/week1"))
    parser.add_argument("--out", type=Path, default=Path("data/week2/neural"))
    parser.add_argument("--backbone", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    run(args)
