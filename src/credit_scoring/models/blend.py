"""Blend: the models' log-odds, weighted by a logistic regression fitted on validation (stacking).

    weights = fit_weights({"scorecard": pd_valid, "lightgbm": pd_valid, ...}, y_valid)
    pd_ = blended_pd({"scorecard": pd_test, "lightgbm": pd_test, ...}, weights)

The blended log-odds are a weighted sum of the models' log-odds. The weights are those of a
logistic regression on the validation applicants: the lowest log loss over every possible set
of weights, found exactly, so no grid of weights is needed. Fitting the log loss keeps the
blended PD calibrated. No intercept: the models' PDs are calibrated already (fitted, it is -0.02).

A weight can be negative, and the scorecard's is: the other models already carry its
information, and taking part of its log-odds back leaves more room for what they add beyond
it. A weight is therefore not an importance.

Tried on the same models and no better: Caruana's ensemble selection (2004) and an exhaustive
grid of weighted means of PDs, in 5% steps, which both find the same weights, and the same
regression without the scorecard.
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

PD_FLOOR = 1e-6  # PDs are kept within [1e-6, 1 - 1e-6] so that their log-odds stay finite


def fit_weights(pds: dict[str, np.ndarray], y) -> dict[str, float]:
    """Weight of each model's log-odds, from its PDs on the validation applicants."""
    log_odds = np.column_stack([to_log_odds(pd_) for pd_ in pds.values()])
    regression = LogisticRegression(fit_intercept=False, max_iter=1000).fit(log_odds, y)
    # rounded: the weights are saved with the metrics, and the report recomputes the blend from them
    return {name: round(float(weight), 4) for name, weight in zip(pds, regression.coef_[0], strict=True)}


def blended_pd(pds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Blended PD: its log-odds are the weighted sum of the models' log-odds."""
    return expit(sum(weight * to_log_odds(pds[name]) for name, weight in weights.items()))


def to_log_odds(pd_: np.ndarray) -> np.ndarray:
    return logit(np.clip(pd_, PD_FLOOR, 1 - PD_FLOOR))
