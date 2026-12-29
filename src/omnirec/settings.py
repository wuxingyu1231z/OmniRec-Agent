from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class AppSection(BaseModel):
    name: str = "OmniRec-Agent"
    version: str = "0.1.0"
    env: str = "local"
    enable_chaos_api: bool = True
    data_dir: str = "data"


class SLASection(BaseModel):
    fast_lane_budget_ms: float = 80.0
    query_hydrate_timeout_ms: float = 15.0
    recall_timeout_ms: float = 35.0
    scorer_timeout_ms: float = 25.0
    agent_step_timeout_ms: float = 1500.0
    agent_total_timeout_ms: float = 4000.0


class CacheSection(BaseModel):
    l1_max_size: int = 4096
    l1_ttl_seconds: float = 30.0
    l2_ttl_seconds: float = 120.0
    negative_ttl_seconds: float = 10.0
    ttl_jitter_ratio: float = 0.15
    redis_url: str = ""


class CircuitBreakerSection(BaseModel):
    window_size: int = 20
    min_calls: int = 8
    failure_rate_threshold: float = 0.5
    recovery_timeout_seconds: float = 15.0
    half_open_max_calls: int = 3


class BulkheadSection(BaseModel):
    vector_recall_max_concurrency: int = 64
    onnx_scorer_max_concurrency: int = 32
    llm_agent_max_concurrency: int = 16


class ResilienceSection(BaseModel):
    circuit_breaker: CircuitBreakerSection = Field(default_factory=CircuitBreakerSection)
    bulkhead: BulkheadSection = Field(default_factory=BulkheadSection)


class RankingSection(BaseModel):
    recall_top_k_per_channel: int = 60
    rrf_k: int = 60
    max_candidates_to_rank: int = 100
    default_top_k: int = 10
    lgbm_weight: float = 0.55
    ctr_weight: float = 0.25
    cvr_weight: float = 0.20
    mmr_lambda: float = 0.78
    brand_window_size: int = 3


class AdsSection(BaseModel):
    max_ads_per_page: int = 2
    min_ad_spacing: int = 3
    min_ad_relevance: float = 0.35
    ecpm_alpha: float = 0.65
    pacing_default: float = 1.0
    freq_cap_per_user: int = 3


class AgentSection(BaseModel):
    session_ttl_seconds: float = Field(default=1800, gt=0)
    llm_mode: str = "rule"
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    max_tool_calls: int = 6
    max_query_rewrites: int = 3
    max_arg_retries: int = 2
    checkpoint_db: str = "data/agent_checkpoints.sqlite"


class Settings(BaseModel):
    app: AppSection = Field(default_factory=AppSection)
    sla: SLASection = Field(default_factory=SLASection)
    cache: CacheSection = Field(default_factory=CacheSection)
    resilience: ResilienceSection = Field(default_factory=ResilienceSection)
    ranking: RankingSection = Field(default_factory=RankingSection)
    ads: AdsSection = Field(default_factory=AdsSection)
    agent: AgentSection = Field(default_factory=AgentSection)

    @property
    def data_path(self) -> Path:
        raw = os.getenv("OMNIREC_DATA_DIR", self.app.data_dir)
        p = Path(raw)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def feature_spec_path(self) -> Path:
        return PROJECT_ROOT / "configs" / "feature_spec.yaml"

    @property
    def checkpoint_path(self) -> Path:
        raw = os.getenv("OMNIREC_CHECKPOINT_DB", self.agent.checkpoint_db)
        p = Path(raw)
        return p if p.is_absolute() else PROJECT_ROOT / p


def load_settings(config_path: str | Path | None = None) -> Settings:
    path = Path(config_path) if config_path else Path(os.getenv("OMNIREC_CONFIG", PROJECT_ROOT / "configs" / "app.yaml"))
    data: dict[str, Any] = {}
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

    settings = Settings.model_validate(data)
    if env_redis := os.getenv("OMNIREC_REDIS_URL"):
        settings.cache.redis_url = env_redis
    if env_llm_mode := os.getenv("OMNIREC_LLM_MODE"):
        settings.agent.llm_mode = env_llm_mode
    if env_api_key := os.getenv("OPENAI_API_KEY"):
        settings.agent.llm_api_key = env_api_key
    if env_base_url := os.getenv("OPENAI_BASE_URL"):
        settings.agent.llm_base_url = env_base_url
    if env_model := os.getenv("OMNIREC_LLM_MODEL"):
        settings.agent.llm_model = env_model
    return settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
