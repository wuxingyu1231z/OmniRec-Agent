"""Replay the original ESCI complex slice through automatic routing, with no ad auction."""
import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from eval.offline_ablation import _compute_ranking_metrics
from omnirec.app_state import create_runtime
from omnirec.schemas.models import AgentShopRequest


async def replay(data_dir: Path) -> dict:
    test = pd.read_parquet(data_dir / "processed/examples_test.parquet")
    # Preserve the old report's precise query selection for this diagnostic only.
    qids = sorted(test.query_id.unique())[:200]
    subset = test[test.query_id.isin(qids) & (test.query_complexity == "complex")]
    rt = create_runtime()
    if rt.settings.cache.redis_url or rt.settings.agent.llm_mode != "rule":
        raise ValueError("Use rule mode without Redis")
    await rt.startup(data_dir)
    rows = []
    try:
        for qid, grp in subset.groupby("query_id"):
            # Separate sessions and identical starting profiles for repeated users.
            uid = str(grp.user_id.iloc[0])
            profile = await rt.feature_store.get_user_profile(uid)
            profile.agent_preferences = {}
            resp = await rt.agent.shop(AgentShopRequest(
                user_id=uid, session_id=f"eval-{qid}", message=str(grp["query"].iloc[0]),
                force_lane="auto", top_k=10, enable_ads=False))
            ids = [it.product_id for it in resp.items]
            truth = dict(zip(grp.product_id.astype(str), grp.esci_gain.astype(int).tolist()))
            _, ndcg, mrr = _compute_ranking_metrics(ids, truth)
            rows.append(dict(qid=int(qid), n=len(ids), lane=resp.lane.value, ndcg10=ndcg,
                             mrr10=mrr, fallback=resp.fallback_level.value))
    finally:
        await rt.shutdown()
    if not rows:
        raise ValueError("Empty complex slice")
    return {"protocol": "legacy diagnostic slice, auto rule, ads off, MMR on, unknown=0",
            "queries": len(rows), "lanes": dict(Counter(r["lane"] for r in rows)),
            "empty": sum(r["n"] == 0 for r in rows),
            "ndcg10": float(np.mean([r["ndcg10"] for r in rows])),
            "mrr10": float(np.mean([r["mrr10"] for r in rows])), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(replay(args.data_dir))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print({k: v for k, v in report.items() if k != "rows"})
