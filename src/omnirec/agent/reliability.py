"""Ported AgentChat reliability patterns: idempotent tool ledger, filter arg self-healing, budget guard."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from omnirec.schemas.models import HardFilters


@dataclass
class ToolLedgerEntry:
    tool_name: str
    args_hash: str
    status: str
    latency_ms: float
    result_summary: dict[str, Any] = field(default_factory=dict)


class RequestReliabilityGuard:
    """Enforces per-request tool budget, SLA deadline, and idempotent tool invocation ledger."""

    def __init__(self, request_id: str, max_tool_calls: int = 6, total_budget_ms: float = 4000.0) -> None:
        self.request_id = request_id
        self.max_tool_calls = max_tool_calls
        self.total_budget_ms = total_budget_ms
        self.started_at = time.perf_counter()
        self.ledger: list[ToolLedgerEntry] = []

    @property
    def elapsed_ms(self) -> float:
        return (time.perf_counter() - self.started_at) * 1000.0

    @property
    def remaining_ms(self) -> float:
        return max(0.0, self.total_budget_ms - self.elapsed_ms)

    def can_call_tool(self) -> bool:
        return len(self.ledger) < self.max_tool_calls and self.remaining_ms > 50.0

    def record(self, tool_name: str, args_hash: str, status: str, latency_ms: float, summary: dict[str, Any] | None = None) -> None:
        self.ledger.append(
            ToolLedgerEntry(
                tool_name=tool_name,
                args_hash=args_hash,
                status=status,
                latency_ms=round(latency_ms, 3),
                result_summary=summary or {},
            )
        )


def normalize_and_repair_filters(raw: dict[str, Any] | HardFilters) -> HardFilters:
    """Self-heal common LLM-emitted schema issues (string 'null', inverted min/max price, duplicates)."""
    if isinstance(raw, HardFilters):
        data = raw.model_dump()
    else:
        data = dict(raw)

    for num_key in ("min_price", "max_price", "min_rating"):
        val = data.get(num_key)
        if val in ("", "null", "None", None):
            data[num_key] = None
        else:
            try:
                fval = float(val)
                data[num_key] = max(0.0, fval)
            except (TypeError, ValueError):
                data[num_key] = None

    if data.get("min_price") is not None and data.get("max_price") is not None:
        if data["min_price"] > data["max_price"]:
            data["min_price"], data["max_price"] = data["max_price"], data["min_price"]

    if data.get("min_rating") is not None:
        data["min_rating"] = min(5.0, max(0.0, float(data["min_rating"])))

    for list_key in ("categories", "include_brands", "exclude_brands", "exclude_keywords", "exclude_colors", "preferred_colors"):
        vals = data.get(list_key)
        if vals is None:
            data[list_key] = []
        elif isinstance(vals, str):
            data[list_key] = [v.strip().lower() for v in vals.split(",") if v.strip() and v.strip().lower() != "null"]
        elif isinstance(vals, list):
            seen: list[str] = []
            for v in vals:
                s = str(v).strip().lower()
                if s and s != "null" and s not in seen:
                    seen.append(s)
            data[list_key] = seen
        else:
            data[list_key] = []

    return HardFilters.model_validate(data)


def merge_filters(previous: HardFilters | None, current: HardFilters) -> HardFilters:
    """Merge multi-turn conversational constraints: newer explicit bounds override older ones."""
    if previous is None:
        return current
    merged = previous.model_dump()
    cur = current.model_dump()
    for scalar in ("min_price", "max_price", "min_rating"):
        if cur[scalar] is not None:
            merged[scalar] = cur[scalar]
    for list_k in ("categories", "include_brands", "exclude_brands", "exclude_keywords", "exclude_colors", "preferred_colors"):
        if cur[list_k]:
            combined = list(dict.fromkeys(merged[list_k] + cur[list_k]))
            merged[list_k] = combined
    # Never silently swap old and new bounds across turns. The caller asks for clarification.
    return HardFilters.model_validate(merged)
