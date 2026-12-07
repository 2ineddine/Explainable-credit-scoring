"""Blend: log-odds weights fitted on validation."""

import numpy as np
import pytest
from scipy.special import expit

from credit_scoring.models.blend import blended_pd, fit_weights


def make_pds(n: int = 20000, seed: int = 0):
    """Two informative models with independent errors, and one that is pure noise."""
    rng = np.random.default_rng(seed)
    signal = rng.normal(size=n)
    y = (rng.random(n) < expit(signal - 2)).astype(int)

    def model(noise: float) -> np.ndarray:
        return expit(signal - 2 + rng.normal(scale=noise, size=n))

    return {"good": model(0.8), "also_good": model(0.8), "noise": rng.uniform(0.01, 0.99, size=n)}, y


def test_both_good_models_count_and_the_noise_does_not():
    pds, y = make_pds()
    weights = fit_weights(pds, y)

    assert weights["good"] > 0.3 and weights["also_good"] > 0.3  # independent errors: both help
    assert abs(weights["noise"]) < 0.05


def test_blend_beats_each_model_on_log_loss():
    pds, y = make_pds()
    blended = blended_pd(pds, fit_weights(pds, y))

    def log_loss(pd_):
        return -np.mean(y * np.log(pd_) + (1 - y) * np.log(1 - pd_))

    assert log_loss(blended) < min(log_loss(pds["good"]), log_loss(pds["also_good"]))


def test_one_model_at_weight_one_gives_its_own_pd():
    pds = {"a": np.array([0.1, 0.2]), "b": np.array([0.3, 0.4])}
    np.testing.assert_allclose(blended_pd(pds, {"b": 1.0}), pds["b"])
    # equal weights on log-odds: the PD whose odds are the geometric mean of the odds
    odds = np.sqrt((0.1 / 0.9) * (0.3 / 0.7))
    assert blended_pd(pds, {"a": 0.5, "b": 0.5})[0] == pytest.approx(odds / (1 + odds))
