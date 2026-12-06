"""Explainable Boosting Machine (Lou, Caruana et al., KDD 2013; InterpretML): a glass box.

    model = EBM(params, seed=42)
    model.fit(X, y, X_valid, y_valid)   # the validation split is not used: see below
    pd_ = model.predict_proba(X)        # probability of default
    model.importance()                  # share of importance per term

Why an EBM: it is additive, like the scorecard,

    log-odds of default = intercept + f1(x1) + f2(x2) + ... + a few f_ij(xi, xj)

so every decision is a sum of one contribution per feature, each read off a curve. But each
f is learnt by boosting, not cut into six bins, and the strongest pairs of features may
interact. It tests how much accuracy a fully readable model gives up against the trees.

Training is the library's: boosting on one feature at a time, in turn, with a tiny learning
rate, so that no feature takes the signal of another; then the pairs. The curves are the
mean of several bagged models, each early-stopped on its own random 15% of the training
applicants. Missing values get their own bin, categories their own value.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier


class EBM:
    """InterpretML's ExplainableBoostingClassifier, same interface as the boosting models."""

    def __init__(self, params: dict, seed: int = 42):
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, X_valid=None, y_valid=None, on_iteration=None) -> EBM:
        """Train on (X, y). Each bag stops on its own share of X: no validation split needed."""
        self.features_ = list(X.columns)
        self.model_ = ExplainableBoostingClassifier(random_state=self.seed, **self.params)
        with warnings.catch_warnings():  # "missing values are not plotted": they are kept on purpose
            warnings.filterwarnings("ignore", message="Missing values detected")
            self.model_.fit(X, np.asarray(y))
        self.best_iteration_ = None  # each bag stops at its own round
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default."""
        return self.model_.predict_proba(X[self.features_])[:, 1]

    def importance(self) -> pd.Series:
        """Share of the total importance (mean absolute contribution) of each term, strongest first.

        A term is a feature, or a pair of features written "A & B".
        """
        importance = pd.Series(self.model_.term_importances(), index=self.model_.term_names_)
        return (importance / importance.sum()).sort_values(ascending=False)
