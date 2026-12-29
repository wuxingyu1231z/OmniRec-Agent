"""Intent Complexity Router: Fast-Slow Lane traffic dispatch."""
from __future__ import annotations

import re
from dataclasses import dataclass

from omnirec.schemas.models import LaneType

CONSTRAINT_PATTERNS = [
    re.compile(r"\b(under|below|less than|max|budget|cheaper than)\s*\$?\d+", re.I),
    re.compile(r"\b(over|above|at least|min)\s*\$?\d+", re.I),
    re.compile(r"\bbetween\s*\$?\d+\s*(and|to|-)\s*\$?\d+", re.I),
    re.compile(r"\b(not|no|without|exclude|avoid)\s+[a-z]+", re.I),
    re.compile(r"\b(compare|vs|versus|difference|recommend|suggest|gift|suitable for|for a|2-day|trip|travel|office|gaming|beginner)\b", re.I),
    re.compile(r"(以内|预算|不要|排除|对比|推荐|适合|送礼|性价比)"),
]


@dataclass(frozen=True)
class RouteDecision:
    lane: LaneType
    complexity_score: float
    reasons: list[str]


def route_intent(
    text: str,
    has_prior_session: bool = False,
    force_lane: str = "auto",
) -> RouteDecision:
    """Route clear/head queries to sub-80ms Fast Lane, complex/multi-constraint queries to Slow Lane Agent."""
    if force_lane == "fast":
        return RouteDecision(lane=LaneType.FAST, complexity_score=0.0, reasons=["forced_fast"])
    if force_lane == "agent":
        return RouteDecision(lane=LaneType.SLOW_AGENT, complexity_score=1.0, reasons=["forced_agent"])

    cleaned = text.strip()
    words = cleaned.split()
    score = 0.0
    reasons: list[str] = []

    if len(words) >= 7:
        score += 0.35
        reasons.append("long_tail_query")
    if "?" in cleaned or "？" in cleaned:
        score += 0.30
        reasons.append("question_intent")

    pattern_hits = 0
    for idx, pat in enumerate(CONSTRAINT_PATTERNS):
        if pat.search(cleaned):
            pattern_hits += 1
            reasons.append(f"constraint_rule_{idx}")
    if pattern_hits > 0:
        score += min(0.75, 0.35 * pattern_hits)

    if has_prior_session:
        score += 0.25
        reasons.append("multi_turn_followup")

    score = min(1.0, round(score, 3))
    lane = LaneType.SLOW_AGENT if score >= 0.45 else LaneType.FAST
    if not reasons:
        reasons.append("head_direct_search")
    return RouteDecision(lane=lane, complexity_score=score, reasons=reasons)
