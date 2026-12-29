"""Shared pytest fixtures building a compact isolated dataset, indices, and ONNX models in tmp_path."""
from __future__ import annotations

from pathlib import Path

import pytest

from offline.build_indices import build_all_indices
from offline.data_pipeline import run_pipeline
from offline.train_lgbm_ranker import train_and_export_lgbm
from offline.train_multitask_din import train_and_export_din_mmoe


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("omnirec_test_data")
    run_pipeline(mode="synthetic", output_dir=base / "processed", max_queries=120, num_products=360, seed=7)
    build_all_indices(data_dir=base)
    train_and_export_lgbm(data_dir=base)
    train_and_export_din_mmoe(data_dir=base, epochs=2, batch_size=64)
    return base
