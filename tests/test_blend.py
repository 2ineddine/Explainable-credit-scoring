"""Ensemble selection: weights chosen on validation."""

import numpy as np
import pytest

from credit_scoring.models.blend import ensemble_selection, weighted_mean


def make_pds(n: int = 5000, seed: int = 0):
    """Two informative models with independent errors, and one that is pure noise."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(signal - 2)))).astype(int)

    def model(noise: float) -> np.ndarray:
        return 1 / (1 + np.exp(-(signal - 2 + rng.normal(scale=noise, size=n))))

    return {"good": model(0.8), "also_good": model(0.8), "noise": rng.uniform(0.01, 0.99, size=n)}, y


def test_weights_sum_to_one_and_skip_the_useless_model():
    pds, y = make_pds()
    weights = ensemble_selection(pds, y)

    assert sum(weights.values()) == pytest.approx(1)
    assert "noise" not in weights
    assert weights["good"] > 0 and weights["also_good"] > 0  # independent errors: both help


def test_weighted_mean():
    pds = {"a": np.array([0.1, 0.2]), "b": np.array([0.3, 0.4])}
    np.testing.assert_allclose(weighted_mean(pds, {"a": 0.75, "b": 0.25}), [0.15, 0.25])
    np.testing.assert_allclose(weighted_mean(pds, {"b": 1.0}), pds["b"])
