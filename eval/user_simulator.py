"""Agent4Rec / ShopAgent-style Automated Multi-Turn E-Commerce User Simulator Evaluation.

Measures:
  - Constraint Satisfaction Rate (price <= max_price, excluded color/brand respected)
  - Grounded SKU Rate (100% real catalog IDs, 0% hallucinated SKUs)
  - Multi-Turn Conversion Rate (user simulator accepts/converts when constraints met)
  - Average Turns & Latency
"""
from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from omnirec.app_state import create_runtime
from omnirec.schemas.models import AgentShopRequest, FeedbackEvent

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


async def run_simulator(data_dir: Path | None = None, num_scenarios: int = 50) -> dict[str, Any]:
    base = data_dir or (PROJECT_ROOT / "data")
    runtime = create_runtime()
    await runtime.startup(data_dir=base)
    assert runtime.agent is not None

    scenarios = build_scenarios(num_scenarios)
    total_items_checked = 0
    constraint_satisfied_items = 0
    grounded_sessions = 0
    hallucination_rejections = 0
    converted_sessions = 0
    latencies_ms: list[float] = []
    tokens_per_session: list[int] = []

    for sc in scenarios:
        sess_id = f"eval_{sc.scenario_id}"
        # Turn 1
        r1 = await runtime.agent.shop(
            AgentShopRequest(user_id=sc.user_id, session_id=sess_id, message=sc.turn1_message, top_k=6, force_lane="agent")
        )
        # Simulate user clicking first returned item to trigger real-time feedback closure
        if r1.items:
            top_item = r1.items[0]
            await runtime.feature_store.record_feedback(
                FeedbackEvent(user_id=sc.user_id, product_id=top_item.product_id, event_type="click", query=sc.turn1_message),
                runtime.products_map.get(top_item.product_id),
            )

        # Turn 2: tightened budget follow-up (tests stateful LangGraph slot merging!)
        r2 = await runtime.agent.shop(
            AgentShopRequest(user_id=sc.user_id, session_id=sess_id, message=sc.turn2_followup, top_k=6, force_lane="agent")
        )

        latencies_ms.extend([r1.latency.total_ms, r2.latency.total_ms])
        tokens_per_session.append(
            r1.token_usage["prompt_tokens"]
            + r1.token_usage["completion_tokens"]
            + r2.token_usage["prompt_tokens"]
            + r2.token_usage["completion_tokens"]
        )
        hallucination_rejections += len(r1.rejected_hallucinated_ids) + len(r2.rejected_hallucinated_ids)

        all_real = all(it.product_id in runtime.products_map for it in (r1.items + r2.items))
        if r1.grounded_sku_verified and r2.grounded_sku_verified and all_real:
            grounded_sessions += 1

        # Verify Turn 2 hard constraints
        session_valid_hits = 0
        for it in r2.items:
            total_items_checked += 1
            price_ok = it.price <= sc.expected_max_price
            color_ok = (sc.expected_excluded_color is None) or (it.color.lower() != sc.expected_excluded_color.lower())
            if price_ok and color_ok:
                constraint_satisfied_items += 1
                session_valid_hits += 1

        if session_valid_hits >= 1:
            converted_sessions += 1

    await runtime.shutdown()

    report = {
        "num_scenarios": num_scenarios,
        "turns_per_scenario": 2,
        "constraint_satisfaction_rate": round(constraint_satisfied_items / max(total_items_checked, 1), 4),
        "grounded_sku_session_rate": round(grounded_sessions / max(num_scenarios, 1), 4),
        "hallucinated_skus_intercepted": hallucination_rejections,
        "multi_turn_conversion_rate": round(converted_sessions / max(num_scenarios, 1), 4),
        "p50_turn_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
        "p95_turn_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        "avg_estimated_tokens_per_session": round(float(np.mean(tokens_per_session)), 1),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-turn shopping simulator evaluation.")
    parser.add_argument("--data-dir", type=str, default=None)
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
