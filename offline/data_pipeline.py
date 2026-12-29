"""Amazon ESCI & Synthetic-Compatible E-Commerce Data Pipeline.

Supports two modes:
  1) --mode esci      : Downloads real Amazon ESCI (us, small_version=1) parquet files
                        from HuggingFace mirror, overlays deterministic catalog pricing,
                        inventory, ad campaign bids, and user interaction sequences.
  2) --mode synthetic : Generates a realistic, zero-network ESCI-schema dataset for
                        instant CI, unit tests, and smoke verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from offline.feature_engineering import default_budget

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ESCI_GAIN_MAP = {"E": 3, "S": 2, "C": 1, "I": 0}

CATEGORY_RULES: list[tuple[str, tuple[str, ...], tuple[float, float]]] = [
    ("audio", ("headphone", "earbud", "speaker", "microphone", "bluetooth", "soundbar"), (24.0, 299.0)),
    ("outdoor", ("backpack", "tent", "hiking", "camping", "jacket", "sleeping bag", "flashlight"), (19.0, 220.0)),
    ("electronics", ("laptop", "keyboard", "mouse", "monitor", "charger", "usb", "cable", "ssd", "webcam"), (12.0, 399.0)),
    ("home", ("coffee", "blender", "vacuum", "lamp", "pillow", "mattress", "air purifier", "chair"), (18.0, 260.0)),
    ("fitness", ("yoga", "dumbbell", "treadmill", "running", "protein", "bottle", "resistance"), (14.0, 180.0)),
    ("fashion", ("shoe", "sneaker", "watch", "sunglass", "wallet", "jeans", "shirt", "dress"), (16.0, 190.0)),
    ("beauty", ("serum", "shampoo", "lotion", "sunscreen", "moisturizer", "trimmer"), (9.0, 95.0)),
    ("kitchen", ("knife", "pan", "skillet", "kettle", "mug", "thermos", "lunch box"), (12.0, 140.0)),
]

SYNTH_CATALOG_BLUEPRINTS: dict[str, dict[str, Any]] = {
    "audio": {
        "brands": ["Sony", "Bose", "Anker", "JBL", "Sennheiser", "Edifier"],
        "types": ["wireless noise cancelling headphones", "bluetooth earbuds", "portable waterproof speaker", "studio usb microphone"],
        "attrs": ["40h battery", "ANC", "low latency", "lightweight", "hi-res audio", "foldable", "usb-c fast charge"],
        "price_range": (25.0, 280.0),
    },
    "outdoor": {
        "brands": ["Osprey", "NorthFace", "Columbia", "Deuter", "Patagonia", "Naturehike"],
        "types": ["waterproof hiking backpack 40L", "ultralight camping tent", "windproof rain jacket", "insulated sleeping bag"],
        "attrs": ["waterproof", "ultralight", "durable ripstop", "breathable", "2-day trip", "ergonomic frame", "rain cover"],
        "price_range": (28.0, 210.0),
    },
    "electronics": {
        "brands": ["Logitech", "Keychron", "Anker", "Samsung", "Dell", "UGREEN"],
        "types": ["mechanical wireless keyboard", "ergonomic vertical mouse", "100W GaN usb-c charger", "portable 2TB NVMe SSD"],
        "attrs": ["silent switches", "mac and windows", "fast charging", "compact travel", "low latency", "aluminum body"],
        "price_range": (18.0, 240.0),
    },
    "home": {
        "brands": ["Dyson", "Philips", "Levoit", "Breville", "OXO", "Shark"],
        "types": ["HEPA air purifier", "programmable drip coffee maker", "cordless stick vacuum", "ergonomic desk lamp"],
        "attrs": ["whisper quiet", "smart timer", "washable filter", "energy saving", "compact design", "warm light"],
        "price_range": (22.0, 260.0),
    },
    "fitness": {
        "brands": ["Nike", "Garmin", "Manduka", "HydroFlask", "Bowflex", "UnderArmour"],
        "types": ["non-slip yoga mat", "insulated stainless water bottle", "adjustable dumbbells", "GPS running smartwatch"],
        "attrs": ["sweatproof", "extra thick", "BPA free", "lightweight", "heart rate monitor", "quick dry"],
        "price_range": (16.0, 220.0),
    },
    "kitchen": {
        "brands": ["Lodge", "Zojirushi", "Cuisinart", "InstantPot", "Stanley", "Zwilling"],
        "types": ["cast iron skillet", "electric gooseneck kettle", "chef stainless steel knife", "insulated travel mug"],
        "attrs": ["dishwasher safe", "non-stick", "temperature control", "ergonomic handle", "leakproof", "durable"],
        "price_range": (15.0, 150.0),
    },
}

COLORS = ["black", "blue", "green", "gray", "white", "red", "silver", "navy", "olive"]


def _stable_hash_float(key: str) -> float:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "big")
    return val / float(2**64 - 1)


def _infer_category_and_price(product_id: str, title: str, description: str) -> tuple[str, float]:
    blob = f"{title} {description}".lower()
    h = _stable_hash_float(f"price:{product_id}")
    for cat, kws, (lo, hi) in CATEGORY_RULES:
        if any(kw in blob for kw in kws):
            price = round(lo + (hi - lo) * (h**1.2), 2)
            return cat, price
    price = round(14.0 + 130.0 * (h**1.3), 2)
    return "general", price


def _enrich_products_df(products_df: pd.DataFrame) -> pd.DataFrame:
    """Attach deterministic e-commerce catalog & advertising attributes."""
    records: list[dict[str, Any]] = []
    for row in products_df.itertuples(index=False):
        pid = str(row.product_id)
        title = str(getattr(row, "product_title", "") or "").strip()
        desc = str(getattr(row, "product_description", "") or "").strip()[:500]
        bullet = str(getattr(row, "product_bullet_point", "") or "").strip()[:400]
        brand = str(getattr(row, "product_brand", "") or "generic").strip() or "generic"
        color = str(getattr(row, "product_color", "") or "unknown").strip().lower() or "unknown"

        cat = getattr(row, "category", None)
        price = getattr(row, "price", None)
        if not cat or pd.isna(cat) or price is None or pd.isna(price):
            cat, price = _infer_category_and_price(pid, title, desc)

        h_rating = _stable_hash_float(f"rating:{pid}")
        h_rev = _stable_hash_float(f"rev:{pid}")
        h_stock = _stable_hash_float(f"stock:{pid}")
        h_ctr = _stable_hash_float(f"ctr:{pid}")
        h_ad = _stable_hash_float(f"ad:{pid}")
        h_bid = _stable_hash_float(f"bid:{pid}")

        rating = round(3.4 + 1.55 * (h_rating**0.7), 2)
        review_count = int(5 + (h_rev**2.2) * 8000)
        stock = 0 if h_stock < 0.03 else int(5 + h_stock * 250)
        item_hist_ctr = round(0.02 + 0.14 * (0.5 * (rating - 3.0) / 2.0 + 0.5 * h_ctr), 4)
        item_hist_cvr = round(item_hist_ctr * (0.22 + 0.25 * h_rating), 4)

        is_ad = h_ad < 0.18
        ad_bid = round(0.35 + 2.4 * h_bid, 2) if is_ad else 0.0
        ad_daily_budget = round(40.0 + 360.0 * h_rev, 2) if is_ad else 0.0
        ad_quality_score = round(0.75 + 0.5 * (rating / 5.0), 3) if is_ad else 1.0

        records.append(
            {
                "product_id": pid,
                "title": title,
                "description": desc,
                "bullet_point": bullet,
                "brand": brand,
                "color": color,
                "category": str(cat),
                "price": float(price),
                "rating": float(rating),
                "review_count": int(review_count),
                "stock": int(stock),
                "item_hist_ctr": float(item_hist_ctr),
                "item_hist_cvr": float(item_hist_cvr),
                "is_ad": bool(is_ad),
                "ad_bid": float(ad_bid),
                "ad_daily_budget": float(ad_daily_budget),
                "ad_quality_score": float(ad_quality_score),
            }
        )
    return pd.DataFrame(records)


def _build_users_and_interactions(
    examples_df: pd.DataFrame,
    products_df: pd.DataFrame,
    num_users: int = 300,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic user profiles and click/conversion labels aligned with ESCI gain."""
    rng = np.random.default_rng(seed)
    prod_lookup = products_df.set_index("product_id")[["category", "brand", "price", "rating", "item_hist_ctr", "item_hist_cvr"]].to_dict("index")
    cat_to_pids = products_df.groupby("category")["product_id"].apply(list).to_dict()
    all_cats = list(cat_to_pids.keys())

    users: list[dict[str, Any]] = []
    for u_idx in range(num_users):
        uid = f"u_{u_idx:04d}"
        fav_cats = list(rng.choice(all_cats, size=min(2, len(all_cats)), replace=False))
        recent_items: list[str] = []
        cat_aff: dict[str, float] = {}
        brand_aff: dict[str, float] = {}
        prices: list[float] = []
        for c_i, cat in enumerate(fav_cats):
            pool = cat_to_pids[cat]
            picks = rng.choice(pool, size=min(3, len(pool)), replace=False)
            cat_aff[cat] = round(0.85 if c_i == 0 else 0.5, 3)
            for pid in picks:
                recent_items.append(str(pid))
                info = prod_lookup[str(pid)]
                b = str(info["brand"]).lower()
                brand_aff[b] = min(1.0, round(brand_aff.get(b, 0.0) + 0.35, 3))
                prices.append(float(info["price"]))
        users.append(
            {
                "user_id": uid,
                "recent_item_ids": recent_items[:8],
                "cat_affinity": cat_aff,
                "brand_affinity": brand_aff,
                "avg_price": round(float(np.mean(prices)) if prices else 65.0, 2),
            }
        )
    users_df = pd.DataFrame(users)
    return users_df, simulate_interactions(examples_df, products_df, users_df, rng)


def simulate_interactions(
    examples_df: pd.DataFrame, products_df: pd.DataFrame, users_df: pd.DataFrame, rng: np.random.Generator,
) -> pd.DataFrame:
    """Simulated labels only. Reuse existing profiles for independent query splits."""
    num_users = len(users_df)
    prod_lookup = products_df.set_index("product_id").to_dict("index")
    user_map = users_df.set_index("user_id").to_dict("index")

    # Assign deterministic users per query_id and simulate clicks/conversions
    unique_qids = examples_df["query_id"].unique()
    qid_to_uid = {qid: f"u_{int(_stable_hash_float(f'q:{qid}') * num_users) % num_users:04d}" for qid in unique_qids}

    enriched_rows = examples_df.copy()
    enriched_rows["user_id"] = enriched_rows["query_id"].map(qid_to_uid)
    enriched_rows["esci_gain"] = enriched_rows["esci_label"].map(ESCI_GAIN_MAP).fillna(0).astype(int)

    clicks: list[int] = []
    convs: list[int] = []
    budgets: list[float] = []
    complexities: list[str] = []
    for row in enriched_rows.itertuples(index=False):
        pinfo = prod_lookup.get(str(row.product_id))
        uinfo = user_map[str(row.user_id)]
        gain = int(row.esci_gain)
        q_str = str(row.query)
        is_complex = len(q_str.split()) >= 6 or any(tok in q_str.lower() for tok in ("under", "without", "not ", "for ", "gift", "best", "budget"))
        complexities.append("complex" if is_complex else "head")

        budget = default_budget(uinfo["avg_price"])
        budgets.append(budget)

        if pinfo is None:
            clicks.append(0)
            convs.append(0)
            continue

        cat_bonus = 0.14 * float(uinfo["cat_affinity"].get(str(pinfo["category"])) or 0.0)
        brand_bonus = 0.10 * float(uinfo["brand_affinity"].get(str(pinfo["brand"]).lower()) or 0.0)
        price_fit = 0.08 if float(pinfo["price"]) <= budget else -0.08
        base_ctr = {3: 0.42, 2: 0.22, 1: 0.11, 0: 0.025}.get(gain, 0.02)
        p_click = float(np.clip(base_ctr + cat_bonus + brand_bonus + price_fit + 0.4 * float(pinfo["item_hist_ctr"]), 0.01, 0.92))
        clicked = int(rng.random() < p_click)

        base_cvr = {3: 0.34, 2: 0.14, 1: 0.06, 0: 0.01}.get(gain, 0.01)
        p_conv = float(np.clip(base_cvr + 0.5 * price_fit + 0.5 * float(pinfo["item_hist_cvr"]), 0.005, 0.75)) if clicked else 0.0
        converted = int(clicked and (rng.random() < p_conv))
        clicks.append(clicked)
        convs.append(converted)

    enriched_rows["budget_max"] = budgets
    enriched_rows["clicked"] = clicks
    enriched_rows["converted"] = convs
    enriched_rows["query_complexity"] = complexities
    return enriched_rows


def generate_synthetic_esci(num_products: int = 2400, num_queries: int = 360, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate deterministic Amazon ESCI schema catalog and labeled query-product pairs."""
    rng = np.random.default_rng(seed)
    categories = list(SYNTH_CATALOG_BLUEPRINTS.keys())
    per_cat = num_products // len(categories)

    prod_rows: list[dict[str, Any]] = []
    idx = 0
    for cat in categories:
        bp = SYNTH_CATALOG_BLUEPRINTS[cat]
        lo, hi = bp["price_range"]
        for i in range(per_cat):
            idx += 1
            brand = str(bp["brands"][i % len(bp["brands"])])
            ptype = str(bp["types"][(i // len(bp["brands"])) % len(bp["types"])])
            color = str(COLORS[(i + idx) % len(COLORS)])
            chosen_attrs = list(rng.choice(bp["attrs"], size=3, replace=False))
            price = round(float(rng.uniform(lo, hi)), 2)
            model_code = f"{brand[:2].upper()}{100 + (idx % 900)}"
            title = f"{brand} {model_code} {ptype.title()} - {color.title()}, {chosen_attrs[0].title()}, {chosen_attrs[1].title()}"
            desc = (
                f"Engineered by {brand}, this {color} {ptype} features {chosen_attrs[0]}, "
                f"{chosen_attrs[1]}, and {chosen_attrs[2]}. Ideal for everyday reliability and travel."
            )
            bullet = " | ".join(chosen_attrs)
            prod_rows.append(
                {
                    "product_id": f"SKU{idx:06d}",
                    "product_title": title,
                    "product_description": desc,
                    "product_bullet_point": bullet,
                    "product_brand": brand,
                    "product_color": color,
                    "product_locale": "us",
                    "category": cat,
                    "price": price,
                }
            )
    raw_products = pd.DataFrame(prod_rows)
    products_df = _enrich_products_df(raw_products)

    # Generate head & complex multi-constraint queries with ESCI graded labels
    ex_rows: list[dict[str, Any]] = []
    ex_id = 0
    for q_idx in range(num_queries):
        cat = categories[q_idx % len(categories)]
        bp = SYNTH_CATALOG_BLUEPRINTS[cat]
        ptype = str(bp["types"][q_idx % len(bp["types"])])
        attr = str(bp["attrs"][q_idx % len(bp["attrs"])])
        brand = str(bp["brands"][q_idx % len(bp["brands"])])
        color = str(COLORS[q_idx % len(COLORS)])

        if q_idx % 3 == 0:
            query = ptype
        elif q_idx % 3 == 1:
            query = f"{brand} {ptype} {attr}"
        else:
            budget_hint = int(bp["price_range"][0] + 0.55 * (bp["price_range"][1] - bp["price_range"][0]))
            exclude_color = COLORS[(q_idx + 2) % len(COLORS)]
            query = f"best {attr} {ptype} under ${budget_hint} not {exclude_color} for travel"

        split = "test" if (q_idx % 5 == 0) else "train"
        cat_prods = products_df[products_df["category"] == cat]
        other_prods = products_df[products_df["category"] != cat]

        # Sample candidate judgments (Exact, Substitute, Complement, Irrelevant)
        exact_mask = cat_prods["title"].str.lower().str.contains(ptype.split()[0], regex=False) & cat_prods["description"].str.lower().str.contains(attr.split()[0], regex=False)
        exact_pool = cat_prods[exact_mask]
        sub_pool = cat_prods[~exact_mask]

        selected: list[tuple[str, str]] = []
        for pid in exact_pool["product_id"].sample(n=min(6, len(exact_pool)), random_state=seed + q_idx).tolist():
            selected.append((str(pid), "E"))
        for pid in sub_pool["product_id"].sample(n=min(8, len(sub_pool)), random_state=seed + q_idx + 1).tolist():
            selected.append((str(pid), "S"))
        for pid in cat_prods["product_id"].sample(n=min(4, len(cat_prods)), random_state=seed + q_idx + 2).tolist():
            if all(p != str(pid) for p, _ in selected):
                selected.append((str(pid), "C"))
        for pid in other_prods["product_id"].sample(n=min(6, len(other_prods)), random_state=seed + q_idx + 3).tolist():
            selected.append((str(pid), "I"))

        for pid, label in selected:
            ex_id += 1
            ex_rows.append(
                {
                    "example_id": ex_id,
                    "query_id": q_idx + 1,
                    "query": query,
                    "product_id": pid,
                    "product_locale": "us",
                    "esci_label": label,
                    "split": split,
                }
            )
    examples_df = pd.DataFrame(ex_rows)
    return products_df, examples_df


def _download_file(url: str, dest: Path) -> Path:
    import httpx

    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
    tmp.replace(dest)
    return dest


def load_real_amazon_esci(
    cache_dir: Path,
    max_queries: int = 2500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Download real Amazon ESCI (us, small_version=1) from HF, hf-mirror, or official GitHub raw."""
    import os
    from huggingface_hub import hf_hub_download

    ex_name = "shopping_queries_dataset_examples.parquet"
    prod_name = "shopping_queries_dataset_products.parquet"

    ex_path: Path | None = None
    prod_path: Path | None = None
    source_tag = ""
    last_error: Exception | None = None

    # 1. Try HuggingFace & hf-mirror endpoints
    hf_endpoints = [os.getenv("HF_ENDPOINT", "https://huggingface.co"), "https://hf-mirror.com"]
    for ep in dict.fromkeys(hf_endpoints):
        try:
            ex_p = hf_hub_download(
                repo_id="khanmu2003/amazon-shopping-queries-dataset",
                filename=ex_name,
                repo_type="dataset",
                cache_dir=str(cache_dir),
                endpoint=ep,
            )
            prod_p = hf_hub_download(
                repo_id="khanmu2003/amazon-shopping-queries-dataset",
                filename=prod_name,
                repo_type="dataset",
                cache_dir=str(cache_dir),
                endpoint=ep,
            )
            ex_path, prod_path = Path(ex_p), Path(prod_p)
            source_tag = f"khanmu2003/amazon-shopping-queries-dataset ({ep})"
            break
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc

    # 2. Fallback to official Amazon Science GitHub raw LFS URLs
    if ex_path is None or prod_path is None:
        try:
            base_url = "https://github.com/amazon-science/esci-data/raw/main/shopping_queries_dataset"
            ex_path = _download_file(f"{base_url}/{ex_name}", cache_dir / ex_name)
            prod_path = _download_file(f"{base_url}/{prod_name}", cache_dir / prod_name)
            source_tag = "github.com/amazon-science/esci-data"
        except Exception as exc:  # pragma: no cover - network dependent
            last_error = exc

    if ex_path is None or prod_path is None:
        raise RuntimeError(f"Failed to download real Amazon ESCI dataset: {last_error}")

    df_ex = pd.read_parquet(ex_path)
    df_prod = pd.read_parquet(prod_path)
    df_ex = df_ex[(df_ex["product_locale"] == "us") & (df_ex["small_version"] == 1)].copy()
    df_prod = df_prod[df_prod["product_locale"] == "us"].copy()

    # Deterministic stratified query sampling preserving official train/test split
    q_splits = df_ex[["query_id", "split"]].drop_duplicates()
    train_qids = q_splits[q_splits["split"] == "train"]["query_id"]
    test_qids = q_splits[q_splits["split"] == "test"]["query_id"]

    n_test = min(int(max_queries * 0.25), len(test_qids))
    n_train = min(max_queries - n_test, len(train_qids))
    kept_qids = set(train_qids.sample(n=n_train, random_state=seed).tolist()) | set(
        test_qids.sample(n=n_test, random_state=seed).tolist()
    )
    df_ex = df_ex[df_ex["query_id"].isin(kept_qids)].copy()
    kept_pids = set(df_ex["product_id"].unique().tolist())
    df_prod = df_prod[df_prod["product_id"].isin(kept_pids)].drop_duplicates(subset=["product_id"]).copy()
    products_df = _enrich_products_df(df_prod)
    return products_df, df_ex[["example_id", "query_id", "query", "product_id", "product_locale", "esci_label", "split"]], source_tag


def run_pipeline(
    mode: str = "synthetic",
    output_dir: Path | None = None,
    max_queries: int = 3500,
    num_products: int = 2400,
    seed: int = 42,
) -> dict[str, Any]:
    out = output_dir or (PROJECT_ROOT / "data" / "processed")
    out.mkdir(parents=True, exist_ok=True)
    raw_cache = PROJECT_ROOT / "data" / "raw_hf"
    raw_cache.mkdir(parents=True, exist_ok=True)

    source_name = "synthetic-esci-compatible"
    if mode == "esci":
        products_df, examples_df, repo_id = load_real_amazon_esci(raw_cache, max_queries=max_queries, seed=seed)
        source_name = f"amazon-esci:{repo_id}"
    else:
        products_df, examples_df = generate_synthetic_esci(num_products=num_products, num_queries=min(max_queries, 360), seed=seed)

    users_df, enriched_examples = _build_users_and_interactions(examples_df, products_df, seed=seed)

    train_df = enriched_examples[enriched_examples["split"] == "train"].reset_index(drop=True)
    test_df = enriched_examples[enriched_examples["split"] == "test"].reset_index(drop=True)

    products_df.to_parquet(out / "products.parquet", index=False)
    users_df.to_parquet(out / "users.parquet", index=False)
    train_df.to_parquet(out / "examples_train.parquet", index=False)
    test_df.to_parquet(out / "examples_test.parquet", index=False)

    meta = {
        "mode": mode,
        "source": source_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "num_products": int(len(products_df)),
        "num_ad_products": int(products_df["is_ad"].sum()),
        "num_users": int(len(users_df)),
        "num_train_examples": int(len(train_df)),
        "num_test_examples": int(len(test_df)),
        "num_train_queries": int(train_df["query_id"].nunique()),
        "num_test_queries": int(test_df["query_id"].nunique()),
        "esci_distribution_test": test_df["esci_label"].value_counts().to_dict(),
    }
    with (out / "dataset_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build OmniRec-Agent Amazon ESCI or synthetic dataset.")
    parser.add_argument("--mode", choices=["synthetic", "esci"], default="synthetic")
    parser.add_argument("--max-queries", type=int, default=3500)
    parser.add_argument("--num-products", type=int, default=2400)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    meta = run_pipeline(mode=args.mode, max_queries=args.max_queries, num_products=args.num_products, seed=args.seed)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
