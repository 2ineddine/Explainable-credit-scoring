"""Discrimination and calibration metrics on cases with known answers."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from credit_scoring.evaluation.metrics import (
    approval_curve,
    approved,
    bootstrap_auc,
    calibration_table,
    evaluate,
    gini,
    hosmer_lemeshow,
    ks_statistic,
)


def test_perfect_ranking():
    y = np.array([0, 0, 0, 1, 1])
    pd_ = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    assert gini(y, pd_) == pytest.approx(1.0)
    assert ks_statistic(y, pd_) == pytest.approx(1.0)


def test_random_ranking_has_no_power():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 50_000)
    pd_ = rng.uniform(size=y.size)
    assert abs(gini(y, pd_)) < 0.02
    assert ks_statistic(y, pd_) < 0.02


def test_calibration_of_a_calibrated_model():
    rng = np.random.default_rng(0)
    pd_ = rng.uniform(0.01, 0.3, 100_000)
    y = (rng.uniform(size=pd_.size) < pd_).astype(int)  # outcomes drawn from the PDs themselves

    table = calibration_table(y, pd_, n_bins=10)
    assert len(table) == 10 and table["n"].sum() == y.size
    assert table["gap"].abs().max() < 0.01
    assert hosmer_lemeshow(y, pd_)[1] > 0.01  # not rejected

    metrics = evaluate(y, pd_)
    assert metrics["ece"] < 0.01
    assert metrics["gini"] == pytest.approx(2 * metrics["auc"] - 1)


def test_calibration_detects_overestimated_pd():
    rng = np.random.default_rng(0)
    true_pd = rng.uniform(0.01, 0.3, 100_000)
    y = (rng.uniform(size=true_pd.size) < true_pd).astype(int)
    assert hosmer_lemeshow(y, true_pd * 1.5)[1] < 1e-6


def test_approval_curve():
    y = np.array([0, 0, 1, 0, 1, 1])
    pd_ = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    # approve the 3 lowest PDs: 1 default in 3; approve everyone: the portfolio rate
    np.testing.assert_allclose(approval_curve(y, pd_, [0.5, 1.0]), [1 / 3, 1 / 2])


def test_bootstrap_auc_is_paired_and_centred():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=2000)
    good = y + rng.normal(size=2000)
    aucs = bootstrap_auc(y, {"good": good, "same": good}, n_resamples=50)

    assert aucs.shape == (50, 2)
    np.testing.assert_allclose(aucs["good"], aucs["same"])  # same resamples for every model
    assert abs(aucs["good"].mean() - roc_auc_score(y, good)) < 0.01


def test_approved_matches_the_approval_curve():
    y = np.array([0, 1, 0, 1, 0, 0])
    pd_ = np.array([0.05, 0.40, 0.10, 0.30, 0.20, 0.15])
    accepted = approved(pd_, 0.5)
    np.testing.assert_array_equal(accepted, [True, False, True, False, False, True])
    assert y[accepted].mean() == approval_curve(y, pd_, [0.5])[0]
