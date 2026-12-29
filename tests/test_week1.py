"""Integration tests for retrieval inputs, evaluation boundaries, and shopping state."""
import asyncio
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.offline_ablation import _compute_ranking_metrics, click_metrics, run_ablation
from offline.feature_engineering import default_budget, tokenize
from offline.train_lgbm_ranker import validation_mask
from omnirec.agent.graph import rule_extract_slots
from omnirec.agent.grounding import verify_grounded_reply
from omnirec.app_state import create_runtime
from omnirec.schemas.models import AgentShopRequest, HardFilters, ServeRequest


@pytest.fixture
async def runtime(test_data_dir: Path, monkeypatch):
    monkeypatch.setenv("OMNIREC_LLM_MODE", "rule")
    monkeypatch.delenv("OMNIREC_REDIS_URL", raising=False)
    rt = create_runtime()
    await rt.startup(test_data_dir)
    try:
        yield rt
    finally:
        await rt.shutdown()


async def test_real_recall_inputs_and_default_budget(runtime):
    engine = runtime.recall_engine
    q = "wireless headphones"
    # Force lexical truncation, while retaining matching items from another channel.
    profile = await runtime.feature_store.get_user_profile("u_0001")
    target = engine.bm25_recall([q], top_k=5)[-1][0]
    engine.item_cf["seed"] = [(target, 1.0)]
    found, errors = await engine.parallel_recall([q], ["seed"], [], 1, False, 5000)
    assert not errors
    row = next(c for c in found if c.product_id == target)
    assert "bm25" not in row.sources
    expected = engine.bm25.get_scores(tokenize(q))[engine.bm25_pids.index(target)]
    assert row.bm25_score == pytest.approx(expected) and expected > 0
    cand = [dict(product_id=target, product=runtime.products_map[target],
                 bm25_score=row.bm25_score, dense_score=row.dense_score)]
    args = q, cand, profile.to_feature_dict(), engine.embeddings, engine.pid_to_idx
    x = runtime.feature_extractor.build_batch(*args)[0]
    offline = runtime.feature_extractor.build_batch(*args, budget_max=default_budget(profile.avg_price))[0]
    np.testing.assert_allclose(x, offline)


def test_validation_is_query_disjoint(test_data_dir):
    df = pd.read_parquet(test_data_dir / "processed/examples_train.parquet")
    split = json.loads((test_data_dir / "models/splits.json").read_text())
    assert set(split["fit"]).isdisjoint(split["dev"])
    assert set(split["fit"] + split["dev"]) == set(df.query_id)
    assert set(df.query_id).isdisjoint(split["test"])
    shuffled = df.sample(frac=1, random_state=8)
    assert set(shuffled.loc[validation_mask(shuffled), "query_id"]) == set(split["dev"])


def test_correct_gains_and_user_gauc():
    assert _compute_ranking_metrics(["c", "a"], {"a": 3, "b": 2, "c": 1}, 1) == (0.5, 1/7, 0.0)
    assert _compute_ranking_metrics(["a", "a"], {"a": 3})[1] == 1.0
    metrics = click_metrics(pd.DataFrame(dict(user_id=list("aabbbc"), clicked=[0, 1, 1, 0, 0, 1],
                                              pred=[0, 1, 0, 1, 1, 1])))
    assert metrics["user_gauc"] == pytest.approx(2/5)
    assert metrics["eligible_rows"] == 5 and metrics["rows"] == 6


async def test_eval_protocol(test_data_dir, tmp_path):
    report = await run_ablation(test_data_dir, 3, test_data_dir / "models", tmp_path / "rows.jsonl")
    assert report["evaluated_queries"] == 3
    assert set(k for k in report["means"] if k.endswith("_recall50")) == {
        "bm25_recall50", "dense_recall50", "rrf_recall50"}
    assert report["paired_ndcg10"]["after - features_fixed"]["delta"] == 0


@pytest.mark.parametrize("lane", ["fast", "agent", "auto"])
async def test_implicit_followup_and_budget(runtime, lane):
    async def ask(text):
        return await runtime.agent.shop(AgentShopRequest(user_id="u", message=text, force_lane=lane))
    first = await ask("wireless headphones")
    assert first.items
    r = await ask("under $125 please")
    assert r.slots.filters.max_price == 125
    assert "headphones" in r.slots.core_query
    assert r.items and all(i.price <= 125 and i.category == "audio" for i in r.items)
    r = await ask("headphones under $20")
    assert not r.items and "could not find" in r.reply


async def test_sessions_and_replay_are_isolated(runtime):
    def request(uid, sid, message):
        return AgentShopRequest(user_id=uid, session_id=sid, request_id="same",
                                force_lane="agent", message=message)
    a = request("a", "default-session", "headphones under $70 not black")
    left, right = await asyncio.gather(runtime.agent.shop(a), runtime.agent.shop(a))
    assert left.items == right.items
    for uid, sid in [("b", "default-session"), ("a", "elsewhere")]:
        b = await runtime.agent.shop(request(uid, sid, "wireless earbuds"))
        assert b.slots.filters.max_price is None and not b.slots.filters.exclude_colors


async def test_impossible_filter_negative_cache_and_l3(runtime):
    req = ServeRequest(query="keyboard", filters=HardFilters(include_brands=["unknown-test-brand"]))
    first = await runtime.mixer.serve(req)
    second = await runtime.mixer.serve(req)
    assert not first.items and not second.items and second.cache_hit == "negative"
    hot = runtime.recall_engine.hot_fallback["global"]
    profile = await runtime.feature_store.get_user_profile(req.user_id)
    profile.disliked_ids.add(hot[0])
    req.filters = HardFilters(min_rating=4.0, exclude_brands=[runtime.products_map[hot[1]]["brand"]])
    result = runtime.mixer._build_l3_static_response(req, "trace", ["failure"], 0)
    assert result.items and all(it.rating >= 4 and it.product_id not in hot[:2] for it in result.items)


def test_revise_color_change_category_and_conflict():
    old = rule_extract_slots("headphones under $90 not black", set())
    relaxed = rule_extract_slots("black is fine now", set(), old)
    assert not relaxed.filters.exclude_colors and relaxed.core_query == "headphones"
    changed = rule_extract_slots("keyboard instead", set(), old)
    assert changed.filters.categories == ["electronics"] and changed.filters.max_price is None
    assert not changed.filters.exclude_colors
    assert rule_extract_slots("over $100", set(), old).needs_clarification
    assert rule_extract_slots("under $25 please", set()).needs_clarification
    assert rule_extract_slots("at least 4 stars", set(), old).filters.min_price is None


async def test_known_id_does_not_authorize_invented_price(runtime):
    page = await runtime.mixer.serve(ServeRequest(query="wireless headphones"))
    item = page.items[0]
    result = verify_grounded_reply(f"[{item.product_id}] costs $99999.00", page.items, "headphones")
    assert result.regenerated and "99999" not in result.safe_reply
    assert f"${item.price:.2f}" in result.safe_reply and result.verified


def test_modifiers_do_not_replace_subject_or_invent_brands():
    first = rule_extract_slots("Best headphones under $70", {"best", "sony"})
    assert not first.filters.include_brands
    second = rule_extract_slots("Keep budget under $40", {"best"}, first)
    assert "headphones" in second.core_query and second.filters.max_price == 40
    assert rule_extract_slots("remove the budget", set(), second).filters.max_price is None


def test_only_explicit_brands_are_hard_filters():
    brands = {"all", "head", "pro", "smart", "apple", "sony", "new balance"}
    for q in ("apple iphone case", "smart lock pro", "canvas head for wigs", "all white boots"):
        assert not rule_extract_slots(q, brands).filters.include_brands
    assert rule_extract_slots("only Sony headphones", brands).filters.include_brands == ["sony"]
    assert rule_extract_slots("shoes brand: new balance", brands).filters.include_brands == ["new balance"]
    assert rule_extract_slots("not Sony headphones", brands).filters.exclude_brands == ["sony"]
    assert rule_extract_slots("keyboard brand: nonexistent", brands).filters.include_brands == ["nonexistent"]
