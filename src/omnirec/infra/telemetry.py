"""Prometheus telemetry and TraceID structured logging."""
from __future__ import annotations

import json
import logging
from contextvars import ContextVar

from prometheus_client import Counter, Gauge, Histogram

TRACE_ID_CTX: ContextVar[str] = ContextVar("trace_id", default="-")

REQUEST_TOTAL = Counter(
    "omnirec_requests_total",
    "Total requests served by OmniRec-Agent",
    labelnames=["endpoint", "lane", "fallback_level", "cache_hit"],
)

REQUEST_LATENCY_MS = Histogram(
    "omnirec_request_latency_ms",
    "End-to-end request latency in milliseconds",
    labelnames=["endpoint", "lane"],
    buckets=(5, 10, 20, 35, 50, 80, 120, 250, 500, 1000, 2500, 5000),
)

STAGE_LATENCY_MS = Histogram(
    "omnirec_stage_latency_ms",
    "Per-stage pipeline latency in milliseconds",
    labelnames=["stage"],
    buckets=(1, 2, 5, 10, 20, 35, 50, 100, 250, 500, 1500),
)

CIRCUIT_BREAKER_STATE = Gauge(
    "omnirec_circuit_breaker_state",
    "Circuit breaker state (0=closed, 1=half_open, 2=open)",
    labelnames=["dependency"],
)

AD_ECPM_SUM = Counter(
    "omnirec_ad_ecpm_total",
    "Cumulative eCPM served across ad impressions",
)

GROUNDING_REJECTIONS = Counter(
    "omnirec_grounding_hallucination_rejected_total",
    "Hallucinated SKU IDs intercepted by Grounded SKU Guard",
)

STATE_TO_NUM = {"closed": 0.0, "half_open": 1.0, "open": 2.0}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "trace_id": TRACE_ID_CTX.get(),
            "message": record.getMessage(),
        }
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger("omnirec")
    if root.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
