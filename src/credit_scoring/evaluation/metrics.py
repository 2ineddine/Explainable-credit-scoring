"""Credit risk validation metrics.

Discrimination (does the model rank risky applicants above safe ones?)
    AUC
    Gini = 2 AUC - 1, the figure risk teams quote
    KS   = largest gap between the cumulative score distributions of defaulters and
           non-defaulters
Calibration (is a 5% PD really 5% of defaults?)
    calibration table: predicted vs observed default rate per PD decile
    Brier score, log loss
    ECE  = share-weighted mean |predicted - observed| over the deciles
    Hosmer-Lemeshow test (on 300k applicants it rejects even tiny gaps: read ECE first)
Uncertainty and business view
    bootstrap AUC: confidence intervals, and paired differences between models
    approval curve: default rate among the approved applicants, by approval rate
    approved: the applicants approved at one approval rate
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, roc_curve


# ============================================================================
# 1. Discrimination
# ============================================================================
def gini(y, pd_) -> float:
    return 2 * roc_auc_score(y, pd_) - 1


def ks_statistic(y, pd_) -> float:
    false_positive_rate, true_positive_rate, _ = roc_curve(y, pd_)
    return float(np.max(true_positive_rate - false_positive_rate))


# ============================================================================
# 2. Calibration
# ============================================================================
def calibration_table(y, pd_, n_bins: int = 10) -> pd.DataFrame:
    """Applicants in equal-size buckets by predicted PD (riskiest last):
    predicted (mean_pd) against observed (default_rate) in each bucket."""
    df = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_)})
    df["bucket"] = pd.qcut(df["pd"].rank(method="first"), n_bins, labels=False) + 1
    table = (
        df.groupby("bucket").agg(n=("y", "size"), defaults=("y", "sum"), mean_pd=("pd", "mean")).reset_index()
    )
    table["default_rate"] = table["defaults"] / table["n"]
    table["gap"] = table["mean_pd"] - table["default_rate"]
    return table


def expected_calibration_error(table: pd.DataFrame) -> float:
    """Mean |predicted - observed| over the buckets, weighted by their size."""
    weights = table["n"] / table["n"].sum()
    return float((weights * table["gap"].abs()).sum())


def hosmer_lemeshow(y, pd_, n_bins: int = 10) -> tuple[float, float]:
    """(statistic, p-value). A small p-value means the PDs are miscalibrated."""
    t = calibration_table(y, pd_, n_bins)
    expected = t["n"] * t["mean_pd"]
    statistic = float(((t["defaults"] - expected) ** 2 / (expected * (1 - t["mean_pd"]))).sum())
    return statistic, float(stats.chi2.sf(statistic, n_bins - 2))


# ============================================================================
# 3. Everything at once
# ============================================================================
def evaluate(y, pd_) -> dict[str, float]:
    """All the metrics of one model on one set of applicants."""
    y = np.asarray(y)
    pd_ = np.asarray(pd_)
    auc = roc_auc_score(y, pd_)
    return {
        "n": int(len(y)),
        "default_rate": float(y.mean()),
        "mean_pd": float(pd_.mean()),
        "auc": float(auc),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y, pd_),
        "brier": float(brier_score_loss(y, pd_)),
        "log_loss": float(log_loss(y, pd_)),
        "ece": expected_calibration_error(calibration_table(y, pd_)),
        "hosmer_lemeshow_p": hosmer_lemeshow(y, pd_)[1],
    }


# ============================================================================
# 4. Uncertainty and business view
# ============================================================================
def bootstrap_auc(y, pds: dict[str, np.ndarray], n_resamples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """AUC of every model on resampled applicants: one row per resample, one column per model.

    Every model is scored on the same resamples, so the difference between two columns
    is a paired comparison (its quantiles give the confidence interval of the difference).
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_resamples):
        sample = rng.integers(0, len(y), size=len(y))  # applicants drawn with replacement
        rows.append({name: roc_auc_score(y[sample], pd_[sample]) for name, pd_ in pds.items()})
    return pd.DataFrame(rows)


def approval_curve(y, pd_, approval_rates) -> np.ndarray:
    """Default rate among the approved applicants, when the lowest PDs are approved first."""
    defaults_so_far = np.cumsum(np.asarray(y)[np.argsort(pd_, kind="stable")])
    n_approved = np.maximum(1, np.round(np.asarray(approval_rates) * len(defaults_so_far)).astype(int))
    return defaults_so_far[n_approved - 1] / n_approved


def approved(pd_, approval_rate: float) -> np.ndarray:
    """True for the applicants approved when the lowest PDs are approved first, up to the rate."""
    order = np.argsort(np.asarray(pd_), kind="stable")  # the same order as approval_curve
    accepted = np.zeros(len(order), dtype=bool)
    accepted[order[: round(approval_rate * len(order))]] = True
    return accepted
