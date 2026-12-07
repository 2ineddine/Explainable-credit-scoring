"""SHAP values of every model, in log-odds of default.

    shap = shap_values(model, X, background)          # Contributions(base, values)
    blend = blend_shap_values({"scorecard": shap, ...}, weights, features)
    shap.log_odds()                                   # base + the sum of the applicant's values

A SHAP value (Lundberg and Lee, 2017) is how much one feature moves an applicant's log-odds of
default away from those of the average applicant. They add up:

    log-odds of default = base + sum of the applicant's SHAP values

Each model gets the method that suits it, exact wherever one exists:
- Boosting models: TreeSHAP (Lundberg et al., 2020), built into each library. Exact.
- EBM: its own terms. In an additive model, a feature's SHAP value is the value of its curve,
  centred on the training applicants. A pair's term is split equally between its two features,
  which is its SHAP value when the term has zero mean along each feature, as the EBM's nearly do.
- Scorecard: coefficient x (WoE - mean WoE of the background). Exact for a logistic regression.
- TabM: integrated gradients (Sundararajan et al., 2017) from each of 16 reference applicants,
  averaged: SHAP values against those references, as estimated by expected gradients (Erion et
  al., 2021; the GradientExplainer of the shap library). The references are one per sixteenth
  of TabM's risk among the background applicants, so that their mean is the average applicant.
  The sum misses the log-odds only by the error of an 8-point integral, measured by the explain
  step. The network's inputs are mapped back to features: one-hot columns are summed, and a
  missing-value flag is shared equally by the features of its block.
Every model's values are then centred on the background applicants, the base taking up the
shift, so that all models are measured from the same average applicant. (XGBoost's TreeSHAP
starts from an average weighted by its training hessians: log-odds -2.44, against -2.95.)

- Blend: its log-odds are a weighted sum of the models' log-odds. SHAP values are linear, so
  its SHAP values are the same weighted sum of the models' values. A model's PD enters the blend
  capped to [1e-6, 1 - 1e-6] (models/blend.py); where it was capped, its SHAP values are scaled
  down in proportion, so that they add up to what enters the blend.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import catboost
import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from credit_scoring.models.blend import PD_FLOOR
from credit_scoring.models.boosting import CatBoost, LightGBM, XGBoost
from credit_scoring.models.ebm import EBM
from credit_scoring.models.scorecard import Scorecard
from credit_scoring.models.tabm import TabMNet

BACKGROUND = 5_000  # training applicants: the average applicant every explanation starts from
REFERENCES = 16  # TabM: reference applicants (more: steadier reasons, slower)
STEPS = 8  # TabM: points on the path from a reference to the applicant (more: exacter sum, slower)
BATCH = 2048  # TabM: applicants per pass


@dataclass
class Contributions:
    """SHAP values of one model: log-odds of default = base + values summed over the features."""

    base: float  # log-odds of default of the average background applicant
    values: pd.DataFrame  # applicants x features, in log-odds (a positive value raises the PD)

    def log_odds(self) -> np.ndarray:
        return self.base + self.values.to_numpy().sum(axis=1)


def shap_values(model, X: pd.DataFrame, background: pd.DataFrame, **tabm_inputs) -> Contributions:
    """SHAP values of a trained model for the applicants X, from the average background applicant.

    TabM also needs blocks=missing_block_members(X_train) (see models/neural_net.py).
    """
    if isinstance(model, LightGBM | XGBoost | CatBoost):
        method = partial(tree_shap, model)
    elif isinstance(model, EBM):
        method = partial(ebm_terms, model)
    elif isinstance(model, Scorecard):
        method = partial(scorecard_shap, model, background=background)
    elif isinstance(model, TabMNet):
        method = partial(integrated_gradients, model, background=background, **tabm_inputs)
    else:
        raise TypeError(f"No SHAP method for {type(model).__name__}")
    return centred(method(X), method(background))


def centred(contributions: Contributions, on_background: Contributions) -> Contributions:
    """Values shifted so that each feature averages 0 over the background; the base takes the shift."""
    shift = on_background.values.mean()
    return Contributions(contributions.base + float(shift.sum()), contributions.values - shift)


def blend_shap_values(
    shap: dict[str, Contributions], weights: dict[str, float], features: list[str]
) -> Contributions:
    """SHAP values of the blend: the weighted sum of the models' (a feature a model lacks counts 0)."""
    values = sum(
        w * capped(shap[name]).reindex(columns=features, fill_value=0.0) for name, w in weights.items()
    )
    return Contributions(base=sum(w * shap[name].base for name, w in weights.items()), values=values)


def capped(contributions: Contributions) -> pd.DataFrame:
    """SHAP values scaled down where the model's PD is capped on its way into the blend."""
    limit = np.log((1 - PD_FLOOR) / PD_FLOOR)  # the log-odds of the cap
    log_odds = contributions.log_odds()
    away = log_odds - contributions.base  # what the SHAP values add up to
    kept = np.clip(log_odds, -limit, limit) - contributions.base
    scale = np.divide(kept, away, out=np.ones_like(away), where=away != 0)
    return contributions.values.mul(scale, axis=0)


# ============================================================================
# 1. Exact methods: boosting models, EBM, scorecard
# ============================================================================
def tree_shap(model, X: pd.DataFrame) -> Contributions:
    """TreeSHAP from the model's library: one column per feature, then the base."""
    data = model.prepare(X)
    if isinstance(model, LightGBM):
        raw = model.model_.predict(data, pred_contrib=True)  # the trees kept by early stopping
    elif isinstance(model, XGBoost):
        matrix = xgb.DMatrix(data, enable_categorical=True)
        trees = (0, model.best_iteration_)  # the booster also holds the trees after the best one
        raw = model.model_.get_booster().predict(matrix, pred_contribs=True, iteration_range=trees)
    else:
        pool = catboost.Pool(data, cat_features=list(model.categories_))
        raw = model.model_.get_feature_importance(pool, type="ShapValues")
    values = pd.DataFrame(raw[:, :-1], index=X.index, columns=model.features_)
    return Contributions(base=float(raw[0, -1]), values=values)


def ebm_terms(model: EBM, X: pd.DataFrame) -> Contributions:
    """The EBM's terms for each applicant, a pair's term split equally between its features."""
    ebm = model.model_
    terms = ebm.eval_terms(X[model.features_])  # applicants x terms, in log-odds
    values = np.zeros((len(X), len(model.features_)))
    for term, features in zip(terms.T, ebm.term_features_, strict=True):
        for feature in features:
            values[:, feature] += term / len(features)
    values = pd.DataFrame(values, index=X.index, columns=model.features_)
    return Contributions(base=float(np.ravel(ebm.intercept_)[0]), values=values)


def scorecard_shap(card: Scorecard, X: pd.DataFrame, background: pd.DataFrame) -> Contributions:
    """Coefficient x (WoE - mean WoE of the background), for each characteristic on the card."""
    woe = card.binner_.transform(X[card.features_], dtype=np.float64)
    mean_woe = card.binner_.transform(background[card.features_], dtype=np.float64).mean()
    coef = card.coef_[card.features_]
    base = card.model_.intercept_[0] + (coef * mean_woe).sum()
    return Contributions(base=float(base), values=(woe - mean_woe) * coef)


# ============================================================================
# 2. TabM: integrated gradients from reference applicants
# ============================================================================
def integrated_gradients(
    model: TabMNet,
    X: pd.DataFrame,
    background: pd.DataFrame,
    blocks: dict[str, list[str]],
    references: int = REFERENCES,
    steps: int = STEPS,
    seed: int = 42,
) -> Contributions:
    """Gradient x (applicant - reference), along the path from each reference, averaged."""
    network = model.model_.eval()  # no dropout
    chosen = reference_applicants(model, background, references, seed)
    reference = torch.from_numpy(model.inputs_.transform(chosen))
    inputs = torch.from_numpy(model.inputs_.transform(X))
    alphas = (np.arange(steps) + 0.5) / steps  # midpoint rule

    attributions = np.zeros(inputs.shape, dtype=np.float32)  # applicants x network inputs
    for start in range(0, len(inputs), BATCH):
        x = inputs[start : start + BATCH]
        total = torch.zeros_like(x)
        for ref in reference:
            for alpha in alphas:
                point = (ref + float(alpha) * (x - ref)).requires_grad_(True)
                (gradient,) = torch.autograd.grad(tabm_log_odds(network, point).sum(), point)
                total += gradient * (x - ref)
        attributions[start : start + len(x)] = (total / (len(reference) * steps)).numpy()

    with torch.no_grad():
        base = float(tabm_log_odds(network, reference).mean())
    to_features = inputs_to_features(model, blocks)
    values = pd.DataFrame(attributions @ to_features, index=X.index, columns=model.features_)
    return Contributions(base=base, values=values)


def reference_applicants(model: TabMNet, background: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """One background applicant drawn at random from each n-th of TabM's risk.

    A plain random draw of 16 applicants could be riskier or safer than average by chance, and
    every explanation would be measured from that wrong average.
    """
    rng = np.random.default_rng(seed)
    by_risk = np.argsort(model.predict_proba(background))
    return background.iloc[[rng.choice(stratum) for stratum in np.array_split(by_risk, n)]]


def tabm_log_odds(network, inputs: torch.Tensor) -> torch.Tensor:
    """Log-odds of TabM's PD, the mean of its members' probabilities."""
    pd_ = torch.sigmoid(network(inputs).squeeze(-1)).mean(dim=1)
    return torch.logit(pd_, eps=1e-6)


def inputs_to_features(model: TabMNet, blocks: dict[str, list[str]]) -> np.ndarray:
    """Network inputs x features: the share of each input's attribution that goes to each feature."""
    prepared = model.inputs_
    owners = [[feature] for feature in prepared.numeric_]  # rank-gauss numbers: one feature each
    owners += [blocks[flag] for flag in prepared.missing_flags_]  # a flag: every feature of its block
    one_hot = prepared.one_hot_
    for feature, categories, rare in zip(
        prepared.categorical_, one_hot.categories_, one_hot.infrequent_categories_, strict=True
    ):
        n_columns = len(categories) - (len(rare) - 1 if rare is not None else 0)  # rare ones pooled
        owners += [[feature]] * n_columns

    position = {feature: i for i, feature in enumerate(model.features_)}
    shares = np.zeros((len(owners), len(model.features_)), dtype=np.float32)
    for row, features in enumerate(owners):
        for feature in features:
            shares[row, position[feature]] = 1 / len(features)
    return shares
