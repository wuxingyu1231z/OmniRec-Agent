"""Week 2 regression checks with tiny fixtures, no downloads or API access."""
import numpy as np
import pandas as pd
import pytest
import torch

from eval.heuristic_ranker import evolve
from eval.neural_search import rerank, snapshots, verify_holdout
from offline.train_neural_search import graded_pairs, mixed_loss, pair_loss, read_splits


def test_pairs_match_positives_and_mine_only_irrelevant_items():
    y = np.array([1, 0, 2, 3, 3, 0])
    scores = np.array([10., 1., 8., 6., 7., 5.])
    pairs = graded_pairs(y, scores, scores, np.random.default_rng(4))
    assert pairs == graded_pairs(y, scores, scores, np.random.default_rng(4))
    assert {p for p, _, _ in pairs} == {3, 4}
    assert all(r in (1, 5) and h == 5 for _, r, h in pairs)
    assert not graded_pairs(y + 1, scores, scores, np.random.default_rng(4))


def test_cross_loss_prefers_higher_gain_and_ignores_ties():
    grades = torch.tensor([[3, 2, 0, 0]])
    good = torch.tensor([[3., 2., 0., 0.]])
    assert pair_loss(good, grades) < pair_loss(-good, grades)
    assert pair_loss(good, grades * 0).item() == 0


def test_mixed_loss_masks_known_collisions_and_absent_negatives():
    v = torch.eye(2)
    mask = ~torch.eye(2, dtype=torch.bool)
    loss = mixed_loss(v, v, v, mask, torch.tensor([False, False]), v)
    assert loss.item() == 0
    assert mixed_loss(v, v, v, mask, torch.tensor([True, False]), v) > loss


def test_rerank_leaves_tail_and_handles_short_pools_and_ties():
    hl = np.array([1., 4., 2., 3.])
    assert rerank(hl, [], 0, 0).tolist() == [1, 3, 2, 0]
    assert rerank(hl, np.array([1., 3.]), 2, 1).tolist() == [3, 1, 2, 0]
    assert rerank(hl, np.ones(4), 20, 1).tolist() == [1, 3, 2, 0]
    with pytest.raises(ValueError):
        rerank(hl, np.ones(1), 2, 1)


@pytest.mark.parametrize("qid, query", [(1, "different"), (9, "  BLUE   Jeans ")])
def test_reject_overlap_by_id_or_text(qid, query):
    old = pd.DataFrame({"query_id": [1], "query": ["blue jeans"]})
    with pytest.raises(ValueError, match="Overlapping"):
        verify_holdout(pd.DataFrame({"query_id": [qid], "query": [query]}), old)


def test_incomplete_fit_or_snapshot_is_rejected(tmp_path):
    import pickle
    df = pd.DataFrame({"query_id": [1, 2, 3], "product_id": ["a", "b", "c"]})
    for name in ("processed", "models", "hl_snapshots"):
        (tmp_path / name).mkdir()
    df.to_parquet(tmp_path / "processed/examples_train.parquet")
    (tmp_path / "models/splits.json").write_text('{"fit":[1], "dev":[2], "test":[4]}')
    with pytest.raises(ValueError, match="query split"):
        read_splits(tmp_path)
    (tmp_path / "hl_snapshots/test.pkl").write_bytes(pickle.dumps([]))
    with pytest.raises(ValueError, match="membership"):
        snapshots(tmp_path, "test", df)


@pytest.mark.parametrize("mode", ["gate", "exception", "lower_gp", "pass", "concurrent_edit"])
def test_heuristic_publication_only_after_acceptance(tmp_path, monkeypatch, mode):
    target = tmp_path / "ranker.py"
    target.write_text("old")

    def fake_gate(path):
        assert path != target and path.read_text() == "new"
        return {"passed": mode != "gate"}

    def fake_eval(split, code_path):
        assert target.read_text() == "old" and code_path != target
        if mode == "exception":
            raise RuntimeError("interrupted")
        if mode == "concurrent_edit" and split == "dev":
            target.write_text("user edit")
        return {"methods": {"hl": {"ndcg10": 0.6, "gp_ndcg10": 0.7 if mode == "lower_gp" else 0.8}}}

    monkeypatch.setattr(evolve, "run_all_gates", fake_gate)
    monkeypatch.setattr(evolve, "evaluate_snapshot", fake_eval)
    args = (target, "old", "new", "fit", "dev", 0.5, 0.8, 0.01)
    if mode in ("exception", "concurrent_edit"):
        with pytest.raises(RuntimeError):
            evolve.evaluate_proposal(*args)
    else:
        assert evolve.evaluate_proposal(*args)[-1] == (mode == "pass")
    assert target.read_text() == {"pass": "new", "concurrent_edit": "user edit"}.get(mode, "old")
    assert list(tmp_path.iterdir()) == [target]


def test_normalized_dev_queries_are_disjoint(tmp_path):
    df = pd.DataFrame({"query_id": [1, 2], "query": ["USB  cable", "usb cable"], "product_id": ["a", "b"]})
    (tmp_path / "processed").mkdir()
    (tmp_path / "models").mkdir()
    df.to_parquet(tmp_path / "processed/examples_train.parquet")
    (tmp_path / "models/splits.json").write_text('{"fit":[1], "dev":[2], "test":[3]}')
    with pytest.raises(ValueError, match="normalized"):
        read_splits(tmp_path)


def test_accessory_optimization_matches_frozen_v3():
    from eval.heuristic_ranker.benchmark_v3 import compare
    from eval.heuristic_ranker.runs.v3_frozen import score_candidates as frozen
    from omnirec.engine.heuristic_ranker import score_candidates

    titles = ["cases", "Bookcase", "Phone case", "Compatible with X", "Lens", "Camera", "Camera X"]
    row = dict(query="camera", candidates=[dict(title=t) for t in titles],
               dense_x=np.zeros((len(titles), 18), dtype=np.float32))
    assert compare([row], frozen, score_candidates)["identical_scores"] == len(titles)
