from __future__ import annotations

import random

import numpy as np
from PIL import Image

from src.classification.metrics import compute_metrics
from src.data.audit import sha256_pixels
from src.utils.common import ensure_dir, load_config, set_seed


def test_sha256_pixels_deterministic(tmp_path: object) -> None:
    path = tmp_path / "sample.png"
    Image.new("RGB", (4, 4), (10, 20, 30)).save(path)
    first = sha256_pixels(path)
    second = sha256_pixels(path)
    assert first[0] == second[0]
    assert len(first[0]) == 64
    assert first[1] == (4, 4)


def test_load_config_defaults() -> None:
    cfg = load_config()
    assert cfg["seed"] == 42
    assert cfg["split"]["train"] == 0.7
    assert cfg["split"]["val"] == 0.15
    assert cfg["split"]["test"] == 0.15


def test_set_seed_reproducible() -> None:
    set_seed(7)
    first = (random.random(), float(np.random.rand()))
    set_seed(7)
    second = (random.random(), float(np.random.rand()))
    assert first == second


def test_ensure_dir(tmp_path: object) -> None:
    path = ensure_dir(tmp_path / "a" / "b")
    assert path.is_dir()


def test_metrics_perfect_and_single_class() -> None:
    truth = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 0, 0]], dtype=int)
    prob = truth.astype(float)
    metrics = compute_metrics(truth, prob, 0.5)
    assert [row["f1"] for row in metrics["per_class"]][:3] == [1.0, 1.0, 1.0]
    assert metrics["hamming_loss"] == 0.0
    single = np.zeros((2, 5), dtype=int)
    result = compute_metrics(single, np.zeros((2, 5)), 0.5)
    assert np.isnan(result["mean_auc"])
    assert result["macro_f1"] == 0.0
