"""Create an isolated ESCI evaluation corpus from a local US sample and its cached source."""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from offline.build_indices import build_all_indices
from offline.data_pipeline import _enrich_products_df, simulate_interactions


def prepare(source: Path, target: Path, size: int, seed: int, exclude: list[Path] | None = None) -> None:
    src, dst = source / "processed", target / "processed"
    if dst.exists():
        raise FileExistsError(f"Use a new evaluation directory. Already present: {dst}")
    cache = source / "raw_hf"
    files = list(cache.glob("datasets--*/snapshots/*/shopping_queries_dataset_examples.parquet"))
    if len(files) != 1:
        raise ValueError("Expected one cached ESCI snapshot under raw_hf")
    train = pd.read_parquet(src / "examples_train.parquet")
    old = pd.read_parquet(src / "examples_test.parquet")
    previous = [old] + [pd.read_parquet(path, columns=["query_id", "query"]) for path in exclude or []]
    used = pd.concat([train, *previous], ignore_index=True)
    cols = ["example_id", "query_id", "query", "product_id", "product_locale", "esci_label", "split"]
    pool = pd.read_parquet(files[0], columns=cols, filters=[
        ("product_locale", "=", "us"), ("small_version", "=", 1), ("split", "=", "test")])
    norm = lambda x: x.str.casefold().str.split().str.join(" ")
    excluded = pool.query_id.isin(used.query_id) | norm(pool["query"]).isin(norm(used["query"]))
    ids = pool[~pool.query_id.isin(pool.query_id[excluded])].query_id.drop_duplicates().sort_values()
    chosen = ids.sample(n=size, random_state=seed)
    test = pool[pool.query_id.isin(chosen)].copy()
    products = pd.read_parquet(src / "products.parquet")
    needed = set(test.product_id) - set(products.product_id)
    chunks = []
    raw = pq.ParquetFile(files[0].with_name("shopping_queries_dataset_products.parquet"))
    for batch in raw.iter_batches(batch_size=32768):
        frame = batch.to_pandas()
        hits = frame[(frame.product_locale == "us") & frame.product_id.isin(needed)]
        if len(hits):
            chunks.append(hits.copy())
    if chunks:
        extra = _enrich_products_df(pd.concat(chunks).drop_duplicates("product_id"))
        products = pd.concat([products, extra], ignore_index=True)
    if not set(test.product_id).issubset(products.product_id):
        raise ValueError("Missing products in cached snapshot")
    users = pd.read_parquet(src / "users.parquet")
    labeled = simulate_interactions(test, products, users, np.random.default_rng(seed))
    dst.mkdir(parents=True)
    for name in ("users.parquet", "examples_train.parquet"):
        shutil.copyfile(src / name, dst / name)
    products.to_parquet(dst / "products.parquet", index=False)
    labeled.to_parquet(dst / "examples_test.parquet", index=False)
    meta = dict(mode="esci", snapshot=files[0].parent.name, seed=seed, num_products=len(products),
                num_train_queries=train.query_id.nunique(), num_test_queries=len(chosen),
                excluded_test_queries=pd.concat(previous).query_id.nunique(), synthetic_behavior=True,
                split="fresh official US small test excluding previous IDs and normalized queries")
    (dst / "dataset_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta, flush=True)
    print(build_all_indices(target, encoder_type="bge", cache_dir=cache.resolve()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument("--target", type=Path, default=Path("data/week1"))
    parser.add_argument("--size", type=int, default=625)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--exclude", type=Path, action="append", help="Additional previously seen query parquet")
    args = parser.parse_args()
    prepare(args.source, args.target, args.size, args.seed, args.exclude)
