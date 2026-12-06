"""Blend: a weighted mean of the challengers' PDs, the weights chosen on validation.

    weights = ensemble_selection({"lightgbm": pd_valid, ...}, y_valid)   # {"lightgbm": 0.45, ...}
    pd_ = weighted_mean({"lightgbm": pd_test, ...}, weights)

Caruana's ensemble selection (2004), a staple of the winning Kaggle blends: start empty
and, round after round, add the model (again, if need be) that most lowers the validation
log loss of the mean. A model's weight is its share of the picks, so a model that does
not help gets none. Averaging probabilities, not ranks, keeps the blended PD calibrated.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import log_loss

ROUNDS = 20  # picks: the weights are multiples of 5%


def ensemble_selection(pds: dict[str, np.ndarray], y, rounds: int = ROUNDS) -> dict[str, float]:
    """Weight of each model (summing to 1), from its PDs on the validation applicants."""
    picks: list[str] = []
    total = np.zeros(len(y))  # sum of the PDs picked so far

    def loss_if_added(name: str) -> float:
        return log_loss(y, (total + pds[name]) / (len(picks) + 1))

    for _ in range(rounds):
        best = min(pds, key=loss_if_added)
        picks.append(best)
        total += pds[best]
    return {name: picks.count(name) / rounds for name in pds if name in picks}


def weighted_mean(pds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Blended PD: the PDs of the weighted models, averaged with their weights."""
    return sum(weight * pds[name] for name, weight in weights.items())
