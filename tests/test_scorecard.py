"""Scorecard: selection rules, coefficient signs and points scaling."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from credit_scoring.models.scorecard import Scorecard


@pytest.fixture(scope="module")
def applicants():
    rng = np.random.default_rng(42)
    n = 30_000
    X = pd.DataFrame(
        {
            "income": rng.lognormal(10, 0.5, n),
            "late_payments": rng.poisson(1.0, n).astype(float),
            "score_ext": rng.uniform(0, 1, n),
            "noise": rng.normal(size=n),
            "housing": rng.choice(["own", "rent", "parents"], n),
        }
    )
    X["score_ext_copy"] = X["score_ext"] + rng.normal(0, 0.01, n)  # near-duplicate
    logit = (
        -2.5
        - 0.8 * (np.log(X["income"]) - 10)
        + 0.5 * X["late_payments"]
        - 2.0 * X["score_ext"]
        + X["housing"].map({"own": -0.3, "rent": 0.3, "parents": 0.0})
    )
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return X, y


@pytest.fixture(scope="module")
def scorecard(applicants):
    X, y = applicants
    return Scorecard(min_iv=0.02, max_correlation=0.7).fit(X, y)


def test_selection(scorecard):
    assert "noise" not in scorecard.features_  # IV too low
    assert not {"score_ext", "score_ext_copy"} <= set(scorecard.features_)  # only one of the twins
    assert {"late_payments", "income"} <= set(scorecard.features_)


def test_all_coefficients_negative(scorecard):
    assert (scorecard.coef_ < 0).all()


def test_higher_score_means_lower_risk(scorecard, applicants):
    X, _ = applicants
    score = scorecard.score(X)
    pd_ = scorecard.predict_proba(X)
    # rank correlation: the score/PD link is a logistic curve, not a line
    assert spearmanr(score, pd_).statistic < -0.99


def test_points_scaling(scorecard, applicants):
    X, _ = applicants
    # Base score and PDO: 600 points <-> odds 50:1, +20 points doubles the odds
    assert scorecard.score_to_pd(600) == pytest.approx(1 / 51)
    odds = lambda pd_: (1 - pd_) / pd_  # noqa: E731
    assert odds(scorecard.score_to_pd(620)) == pytest.approx(2 * odds(scorecard.score_to_pd(600)))

    # The integer score gives back the model PD, up to rounding of the points
    implied = scorecard.score_to_pd(scorecard.score(X))
    assert np.abs(implied - scorecard.predict_proba(X)).max() < 0.02


def test_applicant_points_match_the_printed_table(scorecard, applicants):
    X, _ = applicants
    table = scorecard.points_table_
    points = scorecard.points(X.head(200))
    for feature in scorecard.features_:
        assert set(points[feature]) <= set(table.loc[table["feature"] == feature, "points"])
