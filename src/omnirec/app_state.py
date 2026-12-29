"""Application runtime container wiring all Fast-Lane, Slow-Lane, and HA components."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from omnirec.agent.graph import CommerceRecAgent
from omnirec.engine.mixer import SearchRecMixer
from omnirec.engine.recall import MultiChannelRecallEngine
from omnirec.engine.scorer import ONNXBatchScorer
from omnirec.feature_store.feature_extractor import OnlineFeatureExtractor
from omnirec.feature_store.online_store import OnlineFeatureStore
from omnirec.infra.cache import MultiLevelCache
from omnirec.infra.chaos import ChaosController
from omnirec.infra.circuit_breaker import CircuitBreaker
from omnirec.settings import Settings, load_settings


class AppRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.chaos = ChaosController()

        cb = settings.resilience.circuit_breaker
        bh = settings.resilience.bulkhead
        self.breakers: dict[str, CircuitBreaker] = {
            "vector_recall": CircuitBreaker(
                "vector_recall",
                window_size=cb.window_size,
                min_calls=cb.min_calls,
                failure_rate_threshold=cb.failure_rate_threshold,
                recovery_timeout_seconds=cb.recovery_timeout_seconds,
                half_open_max_calls=cb.half_open_max_calls,
                max_concurrency=bh.vector_recall_max_concurrency,
            ),
            "onnx_ranker": CircuitBreaker(
                "onnx_ranker",
                window_size=cb.window_size,
                min_calls=cb.min_calls,
                failure_rate_threshold=cb.failure_rate_threshold,
                recovery_timeout_seconds=cb.recovery_timeout_seconds,
                half_open_max_calls=cb.half_open_max_calls,
                max_concurrency=bh.onnx_scorer_max_concurrency,
            ),
            "llm": CircuitBreaker(
                "llm",
                window_size=cb.window_size,
                min_calls=cb.min_calls,
                failure_rate_threshold=cb.failure_rate_threshold,
                recovery_timeout_seconds=cb.recovery_timeout_seconds,
                half_open_max_calls=cb.half_open_max_calls,
                max_concurrency=bh.llm_agent_max_concurrency,
            ),
            "redis": CircuitBreaker(
                "redis",
                window_size=cb.window_size,
                min_calls=cb.min_calls,
                failure_rate_threshold=cb.failure_rate_threshold,
                recovery_timeout_seconds=cb.recovery_timeout_seconds,
                half_open_max_calls=cb.half_open_max_calls,
                max_concurrency=128,
            ),
        }

        self.cache = MultiLevelCache(
            l1_max_size=settings.cache.l1_max_size,
            l1_ttl_seconds=settings.cache.l1_ttl_seconds,
            l2_ttl_seconds=settings.cache.l2_ttl_seconds,
            negative_ttl_seconds=settings.cache.negative_ttl_seconds,
            ttl_jitter_ratio=settings.cache.ttl_jitter_ratio,
            redis_url=settings.cache.redis_url,
            chaos=self.chaos,
            redis_breaker=self.breakers["redis"],
        )
        self.feature_store = OnlineFeatureStore(chaos=self.chaos, redis_url=settings.cache.redis_url)
        self.feature_extractor = OnlineFeatureExtractor(settings.feature_spec_path)

        self.products_map: dict[str, dict[str, Any]] = {}
        self.recall_engine: MultiChannelRecallEngine | None = None
        self.scorer: ONNXBatchScorer | None = None
        self.mixer: SearchRecMixer | None = None
        self.agent: CommerceRecAgent | None = None
        self.ready: bool = False

    async def startup(self, data_dir: Path | None = None) -> None:
        base = data_dir or self.settings.data_path
        processed = base / "processed"
        indices_dir = base / "indices"
        models_dir = base / "models"

        products_df = pd.read_parquet(processed / "products.parquet")
        self.products_map = products_df.set_index("product_id").to_dict("index")
        known_brands = {str(b).lower() for b in products_df["brand"].dropna().unique().tolist()}

        await self.cache.initialize()
        await self.feature_store.initialize(processed / "users.parquet")

        self.recall_engine = MultiChannelRecallEngine(
            indices_dir=indices_dir,
            products_map=self.products_map,
            vector_breaker=self.breakers["vector_recall"],
            chaos=self.chaos,
            rrf_k=self.settings.ranking.rrf_k,
        )
        self.scorer = ONNXBatchScorer(
            models_dir=models_dir,
            onnx_breaker=self.breakers["onnx_ranker"],
            chaos=self.chaos,
            lgbm_weight=self.settings.ranking.lgbm_weight,
            ctr_weight=self.settings.ranking.ctr_weight,
            cvr_weight=self.settings.ranking.cvr_weight,
        )
        self.mixer = SearchRecMixer(
            settings=self.settings,
            products_map=self.products_map,
            recall_engine=self.recall_engine,
            scorer=self.scorer,
            feature_store=self.feature_store,
            feature_extractor=self.feature_extractor,
            cache=self.cache,
            breakers=self.breakers,
        )
        self.agent = CommerceRecAgent(
            settings=self.settings,
            mixer=self.mixer,
            feature_store=self.feature_store,
            llm_breaker=self.breakers["llm"],
            chaos=self.chaos,
            known_brands=known_brands,
        )
        self.ready = True

    async def shutdown(self) -> None:
        self.ready = False
        await self.cache.close()
        await self.feature_store.close()


def create_runtime(config_path: str | Path | None = None) -> AppRuntime:
    return AppRuntime(load_settings(config_path))
