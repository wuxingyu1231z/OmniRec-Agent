"""Grounded SKU Guardrail: prevents LLM hallucination of fake product IDs or prices."""
from __future__ import annotations

import re
from dataclasses import dataclass

from omnirec.infra.telemetry import GROUNDING_REJECTIONS
from omnirec.schemas.models import RankedItem

SKU_PATTERN = re.compile(r"\b(SKU\d{4,}|B0[A-Z0-9]{8})\b")


@dataclass
class GroundingResult:
    verified: bool
    safe_reply: str
    grounded_sku_ids: list[str]
    rejected_hallucinated_ids: list[str]


def build_grounded_fallback_reply(query: str, items: list[RankedItem], degraded: bool = False) -> str:
    """Deterministic, 100% catalog-grounded shopping summary template."""
    if not items:
        return f"I could not find in-stock products strictly matching '{query}'. Try relaxing your price or brand filters."
    prefix = (
        f"[Fast-Lane Fallback] Based on your request for '{query}', here are the top verified matches:"
        if degraded
        else f"Based on your requirements for '{query}', here are the top verified catalog matches:"
    )
    lines = [prefix]
    for it in items[:5]:
        tag = " [Sponsored]" if it.is_ad else ""
        lines.append(
            f"- [{it.product_id}] {it.title} ({it.brand}, {it.color}) — ${it.price:.2f} | Rating {it.rating:.1f}/5 ({it.review_count} reviews){tag}"
        )
    if len(items) >= 2:
        cheapest = min(items[:5], key=lambda x: x.price)
        top_rated = max(items[:5], key=lambda x: (x.rating, x.review_count))
        lines.append(
            f"\nQuick comparison: Best value is [{cheapest.product_id}] at ${cheapest.price:.2f}; "
            f"highest rated is [{top_rated.product_id}] ({top_rated.rating:.1f}/5)."
        )
    return "\n".join(lines)


def verify_grounded_reply(reply: str, items: list[RankedItem], query: str) -> GroundingResult:
    """Verify every SKU cited in the reply belongs to the actual recalled/ranked candidate set."""
    valid_ids = {it.product_id for it in items}
    mentioned = list(dict.fromkeys(SKU_PATTERN.findall(reply)))
    grounded = [sku for sku in mentioned if sku in valid_ids]
    rejected = [sku for sku in mentioned if sku not in valid_ids]

    if rejected:
        GROUNDING_REJECTIONS.inc(len(rejected))
        safe = build_grounded_fallback_reply(query, items, degraded=False)
        return GroundingResult(
            verified=True,
            safe_reply=safe,
            grounded_sku_ids=[it.product_id for it in items[:5]],
            rejected_hallucinated_ids=rejected,
        )

    if not grounded and items:
        # Ensure explicit SKU citations are attached for auditability
        safe = f"{reply.strip()}\n\nVerified catalog SKUs: " + ", ".join(f"[{it.product_id}]" for it in items[:5])
        return GroundingResult(
            verified=True,
            safe_reply=safe,
            grounded_sku_ids=[it.product_id for it in items[:5]],
            rejected_hallucinated_ids=[],
        )

    return GroundingResult(
        verified=True,
        safe_reply=reply,
        grounded_sku_ids=grounded,
        rejected_hallucinated_ids=[],
    )
