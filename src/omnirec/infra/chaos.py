"""Chaos Engineering fault-injection controller for deterministic resilience testing."""
from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass

from omnirec.schemas.models import ChaosRule


class ChaosInjectedError(RuntimeError):
    """Raised when a configured chaos rule triggers a synthetic failure."""


@dataclass
class _RuleState:
    enabled: bool = False
    latency_ms: float = 0.0
    error_rate: float = 0.0
    force_error: bool = False


class ChaosController:
    def __init__(self) -> None:
        self._rules: dict[str, _RuleState] = {
            "llm": _RuleState(),
            "vector_recall": _RuleState(),
            "onnx_ranker": _RuleState(),
            "redis": _RuleState(),
            "feature_store": _RuleState(),
        }

    def set_rule(self, rule: ChaosRule) -> dict[str, dict[str, float | bool]]:
        self._rules[rule.dependency] = _RuleState(
            enabled=rule.enabled,
            latency_ms=rule.latency_ms,
            error_rate=rule.error_rate,
            force_error=rule.force_error,
        )
        return self.snapshot()

    def reset(self) -> dict[str, dict[str, float | bool]]:
        for dep in list(self._rules.keys()):
            self._rules[dep] = _RuleState()
        return self.snapshot()

    def snapshot(self) -> dict[str, dict[str, float | bool]]:
        return {
            dep: {
                "enabled": st.enabled,
                "latency_ms": st.latency_ms,
                "error_rate": st.error_rate,
                "force_error": st.force_error,
            }
            for dep, st in self._rules.items()
        }

    async def maybe_inject(self, dependency: str) -> None:
        st = self._rules.get(dependency)
        if st is None or not st.enabled:
            return
        if st.latency_ms > 0:
            await asyncio.sleep(st.latency_ms / 1000.0)
        if st.force_error or (st.error_rate > 0 and random.random() < st.error_rate):
            raise ChaosInjectedError(f"Chaos injected failure on dependency '{dependency}'")
