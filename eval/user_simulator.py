"""Controlled two-turn regression suite. Simulated tasks do not measure conversion."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from omnirec.agent.grounding import verify_grounded_reply
from omnirec.app_state import create_runtime
from omnirec.schemas.models import AgentShopRequest, FeedbackEvent, HardFilters, ServeRequest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SimScenario:
    scenario_id: str
    user_id: str
    turn1_message: str
    turn2_followup: str
    expected_max_price: float
    expected_excluded_color: str | None
    expected_category: str


def build_scenarios(n: int = 50) -> list[SimScenario]:
    templates = [
        ("audio", "I need wireless noise cancelling headphones under $160 not black for travel", "Also keep it under $120 if possible", 120.0, "black"),
        ("outdoor", "Recommend a durable waterproof hiking backpack under $150 not red for 2-day trip", "Make sure it is under $130 and lightweight", 130.0, "red"),
        ("electronics", "Looking for a wireless mechanical keyboard under $140 without blue for office", "Prefer compact under $115", 115.0, "blue"),
        ("home", "Best whisper quiet HEPA air purifier under $180 not white for bedroom", "Under $150 please", 150.0, "white"),
        ("fitness", "Suggest a non-slip yoga mat or running smartwatch under $140 not green", "Keep budget under $110", 110.0, "green"),
        ("kitchen", "Recommend a cast iron skillet or gooseneck kettle under $110 not silver", "Make it under $90 and dishwasher safe", 90.0, "silver"),
    ]
    out: list[SimScenario] = []
    for i in range(n):
        cat, t1, t2, max_p, exc_c = templates[i % len(templates)]
        out.append(
            SimScenario(
                scenario_id=f"sim_{i+1:03d}",
                user_id=f"u_{i % 50:04d}",
                turn1_message=t1,
                turn2_followup=t2,
                expected_max_price=max_p,
                expected_excluded_color=exc_c,
                expected_category=cat,
            )
        )
    return out


# Independent title checks prevent broad category hits from counting as the requested product.
SUBJECTS = {
    "audio": r"headphones?|headsets?|earbuds?",
    "outdoor": r"backpack|rucksack",
    "electronics": r"keyboard",
    "home": r"air purifier|air cleaner",
    "fitness": r"yoga mat|smart ?watch",
    "kitchen": r"skillet|kettle",
}


async def probes(runtime):
    async def ask(uid, sid, text, lane="auto"):
        return await runtime.agent.shop(AgentShopRequest(
            user_id=uid, session_id=sid, message=text, enable_ads=False, force_lane=lane))

    budget = await ask("budget", "budget", "headphones under $20")
    first = await ask("same", "budget2", "wireless headphones")
    second = await ask("same", "budget2", "under $25 please")
    await ask("user_a", "default-session", "headphones under $70 not black", "agent")
    other = await ask("user_b", "default-session", "wireless earbuds", "agent")
    empty = await runtime.mixer.serve(ServeRequest(user_id="empty", query="keyboard", enable_ads=False,
        use_cache=False, filters=HardFilters(include_brands=["impossible-audit-brand-123"])))
    item = first.items[0]
    checked = verify_grounded_reply(f"[{item.product_id}] costs $99999.00", first.items, "headphones")
    return {
        "checks": {
            "budget_or_explicit_no_result": budget.slots.filters.max_price == 20
                and all(it.price <= 20 for it in budget.items)
                and bool(budget.items or "could not find" in budget.reply),
            "subject_and_bound": "headphone" in second.slots.core_query and second.slots.filters.max_price == 25
                and all(it.price <= 25 for it in second.items),
            "user_isolation": other.slots.filters.max_price is None and not other.slots.filters.exclude_colors,
            "no_unrelated_backfill": not empty.items,
            "catalog_price": "99999" not in checked.safe_reply and f"${item.price:.2f}" in checked.safe_reply,
        },
        "budget_prices": [it.price for it in budget.items],
        "followup_query": second.slots.core_query,
        "followup_prices": [it.price for it in second.items],
        "user_b_max_price": other.slots.filters.max_price,
        "user_b_excludes": other.slots.filters.exclude_colors,
        "impossible_brand_items": len(empty.items),
    }


async def run_simulator(data_dir: Path | None = None, num_scenarios: int = 50, lane: str = "auto") -> dict[str, Any]:
    if num_scenarios < 1:
        raise ValueError("Need at least one scenario")
    runtime = create_runtime()
    if runtime.settings.cache.redis_url or runtime.settings.agent.llm_mode != "rule":
        raise ValueError("Run this deterministic regression suite in rule mode without Redis")
    await runtime.startup(data_dir=data_dir or PROJECT_ROOT / "data")
    scenarios = build_scenarios(num_scenarios)
    pages, lats = [], []
    try:
        diagnostics = await probes(runtime)
        for sc in scenarios:
            def request(text):
                return AgentShopRequest(user_id=sc.user_id, session_id=sc.scenario_id,
                                        message=text, top_k=6, force_lane=lane, enable_ads=False)

            r1 = await runtime.agent.shop(request(sc.turn1_message))
            if r1.items:
                pid = r1.items[0].product_id
                await runtime.feature_store.record_feedback(
                    FeedbackEvent(user_id=sc.user_id, product_id=pid, event_type="click"), runtime.products_map[pid])
            r2 = await runtime.agent.shop(request(sc.turn2_followup))
            lats.extend([r1.latency.total_ms, r2.latency.total_ms])
            items = r2.items
            n_valid = sum(it.price <= sc.expected_max_price and
                          sc.expected_excluded_color not in re.findall("[a-z]+", it.color.lower()) for it in items)
            category_ok = bool(items) and all(it.category == sc.expected_category for it in items)
            title_hit = any(re.search(SUBJECTS[sc.expected_category], it.title, re.I) for it in items[:3])
            pages.append(dict(category=sc.expected_category, n=len(items), valid=n_valid,
                              second_lane=r2.lane.value, category_ok=category_ok, title_hit=title_hit,
                              success=category_ok and title_hit and n_valid == len(items),
                              known_ids=bool(items) and all(it.product_id in runtime.products_map for it in items)))
    finally:
        await runtime.shutdown()

    def count(key):
        return sum(int(p[key]) for p in pages)

    return {
        "protocol": "v2 rule, no ads, simulated click on first result; second turn only; no conversion labels",
        "lane": lane, "scenarios": len(pages), "distinct_templates": len(set(s.turn1_message for s in scenarios)),
        "probes": diagnostics, "empty_pages": sum(p["n"] == 0 for p in pages),
        "nonempty_known_id_pages": count("known_ids"), "total_items": count("n"),
        "item_budget_color_rate": count("valid") / count("n") if count("n") else None,
        "all_items_category_pages": count("category_ok"), "subject_hit_at_3_pages": count("title_hit"),
        "successful_pages": count("success"), "task_success_rate": count("success") / len(pages),
        "per_category": {cat: [sum(p["success"] for p in pages if p["category"] == cat),
                               sum(p["category"] == cat for p in pages)] for cat in SUBJECTS},
        "slow_second_turns": sum(p["second_lane"] == "slow_agent" for p in pages),
        "p95_turn_latency_ms": float(np.percentile(lats, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-turn shopping simulator evaluation.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--lane", choices=["auto", "fast", "agent"], default="auto")
    parser.add_argument("--scenarios", type=int, default=50)
    parser.add_argument("--output", type=str, default=str(PROJECT_ROOT / "eval" / "reports" / "simulator_latest.json"))
    args = parser.parse_args()

    report = asyncio.run(run_simulator(Path(args.data_dir) if args.data_dir else None, num_scenarios=args.scenarios))
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
