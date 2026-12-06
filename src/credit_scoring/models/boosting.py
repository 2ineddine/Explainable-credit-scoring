"""LightGBM, XGBoost and CatBoost behind one interface: the models of the top Kaggle solutions.

    model = BOOSTERS["xgboost"](params, early_stopping_rounds=200, seed=42)
    model.fit(X, y, X_valid, y_valid, on_iteration=report)   # report(trees, auc, logloss)
    pd_ = model.predict_proba(X)                               # probability of default
    model.importance()                                         # share of importance per feature

Shared choices
- Early stopping on the validation log loss: a proper scoring rule, so the kept model
  gives calibrated PDs, not only a good ranking.
- No class weights, for the same reason: re-weighting the 8% defaulters inflates every PD.
- Missing values and categories are handled natively by each library.
"""

from __future__ import annotations

import catboost
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

MAX_TREES = 10_000  # an upper bound: early stopping decides
REPORT_EVERY = 10  # trees between two progress reports


# ============================================================================
# 1. Shared interface
# ============================================================================
class Booster:
    """Common plumbing; each library fills in _fit() and _importance()."""

    def __init__(self, params: dict, early_stopping_rounds: int = 200, seed: int = 42):
        self.params = params  # library-specific hyperparameters, from the config
        self.early_stopping_rounds = early_stopping_rounds
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, X_valid: pd.DataFrame, y_valid, on_iteration=None) -> Booster:
        """Train on (X, y), early-stopped on (X_valid, y_valid).

        on_iteration(trees, valid_auc, valid_logloss) is called every REPORT_EVERY trees.
        """
        self.features_ = list(X.columns)
        self.categories_ = {  # text column -> categories seen in training
            col: sorted(X[col].dropna().astype(str).unique())
            for col in X.columns
            if not pd.api.types.is_numeric_dtype(X[col])
        }
        report = on_iteration or _ignore
        self._fit(self._prepare(X), np.asarray(y), self._prepare(X_valid), np.asarray(y_valid), report)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default."""
        return self.model_.predict_proba(self._prepare(X))[:, 1]

    def importance(self) -> pd.Series:
        """Share of the total importance of each feature, strongest first."""
        importance = self._importance().reindex(self.features_).fillna(0)
        return (importance / importance.sum()).sort_values(ascending=False)

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """Text columns -> categoricals with the training categories (a new one -> missing)."""
        X = X[self.features_].copy()
        for col, categories in self.categories_.items():
            known = X[col].where(X[col].isin(categories))
            X[col] = pd.Categorical(known, categories=categories)
        return X


def _ignore(*args) -> None:
    """Default progress callback: do nothing."""


# ============================================================================
# 2. LightGBM: leaf-wise trees, the workhorse of the winning solutions
# ============================================================================
class LightGBM(Booster):
    def _fit(self, X, y, X_valid, y_valid, report):
        self.model_ = lgb.LGBMClassifier(
            n_estimators=MAX_TREES,
            metric=["binary_logloss", "auc"],  # the first one drives early stopping
            random_state=self.seed,
            verbose=-1,
            **self.params,
        )
        self.model_.fit(
            X,
            y,
            eval_X=(X_valid,),
            eval_y=(y_valid,),
            callbacks=[
                lgb.early_stopping(self.early_stopping_rounds, first_metric_only=True, verbose=False),
                LightGBMProgress(report),
            ],
        )
        self.best_iteration_ = self.model_.best_iteration_

    def _importance(self) -> pd.Series:
        gain = self.model_.booster_.feature_importance("gain")
        return pd.Series(gain, index=self.features_)


class LightGBMProgress:
    """LightGBM callback: report the validation metrics every REPORT_EVERY trees."""

    def __init__(self, report):
        self.report = report

    def __call__(self, env) -> None:
        trees = env.iteration + 1
        if trees % REPORT_EVERY == 0:
            metrics = {name: value for _, name, value, *_ in env.evaluation_result_list}
            self.report(trees, metrics["auc"], metrics["binary_logloss"])


# ============================================================================
# 3. XGBoost: depth-wise trees, a different bias (useful in the blend)
# ============================================================================
class XGBoost(Booster):
    def _fit(self, X, y, X_valid, y_valid, report):
        self.model_ = xgb.XGBClassifier(
            n_estimators=MAX_TREES,
            tree_method="hist",
            enable_categorical=True,
            max_cat_to_onehot=1,  # always split categories by groups, never one-hot
            eval_metric=["auc", "logloss"],  # the last one drives early stopping
            early_stopping_rounds=self.early_stopping_rounds,
            callbacks=[XGBoostProgress(report)],
            random_state=self.seed,
            n_jobs=-1,
            **self.params,
        )
        self.model_.fit(X, y, eval_set=[(X_valid, y_valid)], verbose=False)
        # The callback is only needed while training, and could not be saved with the model.
        # (set_params() would also reset the booster's metrics: assign the attribute.)
        self.model_.callbacks = None
        self.best_iteration_ = self.model_.best_iteration + 1

    def _importance(self) -> pd.Series:
        return pd.Series(self.model_.get_booster().get_score(importance_type="total_gain"))


class XGBoostProgress(xgb.callback.TrainingCallback):
    """XGBoost callback: report the validation metrics every REPORT_EVERY trees."""

    def __init__(self, report):
        super().__init__()
        self.report = report

    def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
        trees = epoch + 1
        if trees % REPORT_EVERY == 0:
            metrics = evals_log["validation_0"]
            self.report(trees, metrics["auc"][-1], metrics["logloss"][-1])
        return False  # False = keep training


# ============================================================================
# 4. CatBoost: ordered target statistics for categories, robust default settings
# ============================================================================
class CatBoost(Booster):
    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        """CatBoost encodes categories itself and wants them as plain text."""
        X = X[self.features_].copy()
        for col in self.categories_:
            X[col] = X[col].astype("object").where(X[col].notna(), "missing").astype(str)
        return X

    def _fit(self, X, y, X_valid, y_valid, report):
        self.model_ = catboost.CatBoostClassifier(
            iterations=MAX_TREES,
            eval_metric="Logloss",  # drives early stopping
            custom_metric=["AUC"],  # only reported
            od_type="Iter",
            od_wait=self.early_stopping_rounds,
            use_best_model=True,
            random_seed=self.seed,
            verbose=False,
            allow_writing_files=False,
            **self.params,
        )
        self.model_.fit(
            X,
            y,
            cat_features=list(self.categories_),
            eval_set=(X_valid, y_valid),
            callbacks=[CatBoostProgress(report)],
        )
        self.best_iteration_ = self.model_.get_best_iteration() + 1

    def _importance(self) -> pd.Series:
        return pd.Series(self.model_.get_feature_importance(), index=self.features_)


class CatBoostProgress:
    """CatBoost callback: report the validation metrics every REPORT_EVERY trees."""

    def __init__(self, report):
        self.report = report

    def after_iteration(self, info) -> bool:
        metrics = info.metrics.get("validation", {})
        if info.iteration % REPORT_EVERY == 0 and "AUC" in metrics:
            self.report(info.iteration, metrics["AUC"][-1], metrics["Logloss"][-1])
        return True  # True = keep training


# The models the config can ask for, by name
BOOSTERS = {"lightgbm": LightGBM, "xgboost": XGBoost, "catboost": CatBoost}
