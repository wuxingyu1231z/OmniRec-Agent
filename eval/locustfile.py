"""Locust High-Concurrency Mixed Traffic Load Test (70% Fast Lane / 20% Feedback+Feed / 10% Slow Agent)."""
from __future__ import annotations

import random

from locust import HttpUser, between, task

HEAD_QUERIES = [
    "wireless noise cancelling headphones",
    "waterproof hiking backpack",
    "mechanical wireless keyboard",
    "HEPA air purifier",
    "non-slip yoga mat",
    "cast iron skillet",
    "bluetooth earbuds",
    "ergonomic vertical mouse",
]

COMPLEX_AGENT_QUERIES = [
    "I need a durable waterproof hiking backpack under $120 not black for 2-day trip",
    "Recommend wireless noise cancelling headphones under $150 not red for travel",
    "Best ergonomic mechanical keyboard under $130 without white for office",
    "Suggest a whisper quiet HEPA air purifier under $160 for bedroom",
]


class OmniRecMixedUser(HttpUser):
    wait_time = between(0.05, 0.25)

    def on_start(self) -> None:
        self.user_id = f"u_{random.randint(0, 199):04d}"
        self.session_id = f"locust_sess_{random.randint(1, 50000)}"

    @task(7)
    def fast_lane_head_search(self) -> None:
        # 50% hot repeated user+query (cache hit) / 50% varied user (cold compute)
        uid = "u_0001" if random.random() < 0.5 else self.user_id
        q = random.choice(HEAD_QUERIES)
        with self.client.post(
            "/v1/recsys/serve",
            json={"user_id": uid, "query": q, "top_k": 10, "enable_ads": True, "enable_mmr": True},
            name="/v1/recsys/serve [FastLane]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif not resp.json().get("items"):
                resp.failure("Empty items returned")

    @task(2)
    def personalized_feed_and_feedback(self) -> None:
        with self.client.post(
            "/v1/recsys/serve",
            json={"user_id": self.user_id, "query": "", "top_k": 10, "enable_ads": True},
            name="/v1/recsys/serve [Feed]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            items = resp.json().get("items") or []
            if items:
                pick = items[0]
                self.client.post(
                    "/v1/events/feedback",
                    json={"user_id": self.user_id, "product_id": pick["product_id"], "event_type": "click", "is_ad": pick["is_ad"]},
                    name="/v1/events/feedback",
                )

    @task(1)
    def slow_lane_agent_shop(self) -> None:
        q = random.choice(COMPLEX_AGENT_QUERIES)
        with self.client.post(
            "/v1/agent/shop",
            json={"user_id": self.user_id, "session_id": self.session_id, "message": q, "top_k": 6},
            name="/v1/agent/shop [SlowAgent]",
            catch_response=True,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            elif not resp.json().get("grounded_sku_verified"):
                resp.failure("Unverified SKU grounding")
