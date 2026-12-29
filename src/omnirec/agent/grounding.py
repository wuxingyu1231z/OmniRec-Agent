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
    regenerated: bool = False


def build_grounded_fallback_reply(query: str, items: list[RankedItem], degraded: bool = False) -> str:
    """Deterministic, 100% catalog-grounded shopping summary template."""
    if not items:
        return f"I could not find in-stock products strictly matching '{query}'. Would you like to change the budget or another constraint?"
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
    """Treat generated text as a list of citations only. Render all facts from catalog rows."""
    by_id = {it.product_id: it for it in items}
    # Also support non-B0 ASINs and arbitrary bracketed catalog keys.
    mentions = re.findall(r"\[([^\[\]\n]{1,128})\]", reply)
    if "Sponsored" in mentions:
        mentions = [m for m in mentions if m != "Sponsored"]
    mentions = list(dict.fromkeys(mentions + SKU_PATTERN.findall(reply)))
    rejected = [pid for pid in mentions if pid not in by_id]
    if rejected:
        GROUNDING_REJECTIONS.inc(len(rejected))
    selected = [by_id[p] for p in mentions if p in by_id]
    if rejected or not selected:
        selected = items
    selected = selected[:5]
    safe = build_grounded_fallback_reply(query, selected, degraded=reply.startswith("[Fast-Lane Fallback]"))
    return GroundingResult(True, safe, [item.product_id for item in selected], rejected, safe != reply)
