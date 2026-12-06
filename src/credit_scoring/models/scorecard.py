"""Logistic regression scorecard on WoE values: the model a regulator can read.

fit() in five steps
1. WoE-bin every candidate characteristic (training applicants only).
2. Keep the characteristics with min_iv <= IV <= max_iv.
3. Walk them by decreasing IV; drop one too correlated with a characteristic already kept.
4. Logistic regression, then a sign check: with WoE = ln(%good / %bad), every coefficient
   must be negative (more evidence of "good" must lower the PD). A characteristic with a
   positive coefficient is dropped and the model refitted.
5. Points table: score = offset + factor * ln(odds good:bad), with
   factor = PDO / ln 2 and offset = base_score - factor * ln(base_odds),
   shared equally between the characteristics.

    card = Scorecard().fit(X, y)
    card.points_table_            # one row per bin: the printed scorecard
    card.score(X)                 # total points, higher = safer
    card.predict_proba(X)         # probability of default
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_scoring.models.woe import WoEBinner

log = logging.getLogger(__name__)


class Scorecard:
    def __init__(
        self,
        woe: dict | None = None,
        min_iv: float = 0.02,
        max_iv: float = 0.8,
        max_correlation: float = 0.7,
        max_features: int = 20,
        C: float = 1.0,
        base_score: float = 600,
        base_odds: float = 50,
        pdo: float = 20,
    ):
        self.woe = woe or {}  # WoEBinner settings
        self.min_iv = min_iv  # below: not predictive
        self.max_iv = max_iv  # above: suspect leakage
        self.max_correlation = max_correlation  # between WoE-transformed characteristics
        self.max_features = max_features
        self.C = C  # inverse L2 regularisation strength
        # Points scaling: base_score points at odds of base_odds:1, pdo points double the odds
        self.factor = pdo / np.log(2)
        self.offset = base_score - self.factor * np.log(base_odds)

    # ---- Fitting ---------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y, on_progress=None) -> Scorecard:
        """on_progress(done, total) is called while binning, one call per column."""
        y = np.asarray(y)

        # 1. WoE binning
        self.binner_ = WoEBinner(**self.woe).fit(X, y, on_progress)
        self.iv_ = self.binner_.iv_

        # 2. IV filter
        candidates = self._filter_by_iv()

        # 3. Correlation filter
        X_woe = self.binner_.transform(X[candidates])
        kept = self._drop_correlated(X_woe, candidates)
        log.info(
            "%d characteristics -> %d after the IV filter -> %d after the correlation filter",
            len(self.iv_),
            len(candidates),
            len(kept),
        )

        # 4. Logistic regression with sign check
        self.features_, self.coef_ = self._fit_with_sign_check(X_woe, y, kept)

        # 5. Points table
        self.points_table_ = self._points_table()
        log.info("Scorecard on %d characteristics", len(self.features_))
        return self

    def _filter_by_iv(self) -> list[str]:
        """Characteristics with an IV between min_iv and max_iv, strongest first."""
        iv = self.iv_
        suspicious = iv[iv > self.max_iv]
        if len(suspicious):
            log.warning(
                "IV > %.2f, excluded as possible leakage: %s", self.max_iv, suspicious.round(3).to_dict()
            )
        return iv[(iv >= self.min_iv) & (iv <= self.max_iv)].index.tolist()

    def _drop_correlated(self, X_woe: pd.DataFrame, candidates: list[str]) -> list[str]:
        """Walk by decreasing IV; keep a characteristic only if it is not too correlated
        with one already kept (correlated characteristics make unstable coefficients)."""
        corr = X_woe.corr().abs()
        kept: list[str] = []
        for feature in candidates:
            if len(kept) == self.max_features:
                break
            if all(corr.loc[feature, other] < self.max_correlation for other in kept):
                kept.append(feature)
        return kept

    def _fit_with_sign_check(self, X_woe: pd.DataFrame, y, kept: list[str]) -> tuple[list[str], pd.Series]:
        """Refit until every coefficient is negative, dropping the weakest wrong-signed one each time."""
        kept = list(kept)
        while True:
            self.model_ = LogisticRegression(C=self.C, max_iter=2000).fit(X_woe[kept], y)
            coef = pd.Series(self.model_.coef_[0], index=kept)
            wrong_sign = coef[coef >= 0].index
            if len(wrong_sign) == 0:
                return kept, coef
            weakest = self.iv_[wrong_sign].idxmin()
            log.info("Sign check: dropping %s (coefficient %+.3f)", weakest, coef[weakest])
            kept.remove(weakest)

    def _points_table(self) -> pd.DataFrame:
        """One row per bin of each kept characteristic, with its integer points."""
        tables = []
        for feature in self.features_:
            t = self.binner_.bins_[feature].table()
            t["points"] = self._points(t["woe"], self.coef_[feature]).round().astype(int)
            tables.append(t)
        return pd.concat(tables, ignore_index=True)

    def _points(self, woe, beta):
        """Points of a bin: its share of the score offset + factor * ln(odds)."""
        k = len(self.features_)
        intercept = self.model_.intercept_[0]
        return -(beta * woe + intercept / k) * self.factor + self.offset / k

    # ---- Scoring ---------------------------------------------------------------
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default."""
        X_woe = self.binner_.transform(X[self.features_])
        return self.model_.predict_proba(X_woe)[:, 1]

    def points(self, X: pd.DataFrame) -> pd.DataFrame:
        """Integer points per characteristic (rounded like the printed table)."""
        woe = self.binner_.transform(X[self.features_], dtype=np.float64)
        betas = self.coef_[self.features_].to_numpy()
        return self._points(woe, betas).round().astype(int)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Total points: the higher, the safer."""
        return self.points(X).sum(axis=1).to_numpy()

    def score_to_pd(self, score) -> np.ndarray:
        """Probability of default implied by a total score."""
        return 1 / (1 + np.exp((np.asarray(score, float) - self.offset) / self.factor))

    def importance(self) -> pd.Series:
        """Information Value of the characteristics on the card, strongest first."""
        return self.iv_[self.features_].sort_values(ascending=False)
