"""Step 5: train every model and compare them.

1. Load the train / valid / test applicants (the same inputs for every model).
2. Scorecard: the interpretable benchmark.
3. Challengers: LightGBM, XGBoost, CatBoost, TabM and an Explainable Boosting Machine,
   each early-stopped on held-out applicants.
4. Blend: the log-odds of the scorecard and the challengers, weighted by a logistic
   regression fitted on validation (stacking).
5. Compare: every model scored on every split. Models are chosen on validation;
   the test split is used only here, as the unbiased estimate.

    python -m credit_scoring.pipeline.step5_train                  # every model of the config
    python -m credit_scoring.pipeline.step5_train --sample 20000   # quick run on a sample
    python -m credit_scoring.pipeline.step5_train --only ebm       # retrain one, reuse the others
    python -m credit_scoring.pipeline.step5_train --only blend     # reweight the saved models

Outputs: artifacts/models/<model>.joblib, artifacts/reports/ (comparison, calibration,
importance, learning curves, scorecard tables) and the dashboard events.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from credit_scoring.config import get_paths, load_config, setup_logging
from credit_scoring.datasets import SPLITS, load_splits
from credit_scoring.evaluation.metrics import calibration_table, evaluate
from credit_scoring.models.blend import blended_pd, fit_weights
from credit_scoring.models.boosting import BOOSTERS
from credit_scoring.models.ebm import EBM
from credit_scoring.models.neural_net import NeuralNet
from credit_scoring.models.scorecard import Scorecard
from credit_scoring.models.tabm import TabMNet
from credit_scoring.tracking import emit, progress, stage

log = logging.getLogger(__name__)

TOP_FEATURES = 15  # drivers sent to the dashboard

# Challengers other than the boosting models: trained when the config has their block
OTHER_CHALLENGERS = {"neural_net": NeuralNet, "tabm": TabMNet, "ebm": EBM}


@dataclass
class TrainedModel:
    """What the comparison needs from a trained model (the model itself is saved to disk)."""

    pds: dict[str, np.ndarray]  # predicted PD on each split
    n_inputs: int  # characteristics or features used
    seconds: float = 0.0  # training time
    importance: pd.Series | None = None  # main drivers, strongest first
    importance_label: str = ""  # what the importance measures
    best_iteration: int | None = None  # trees (or epochs) kept by early stopping
    weights: dict[str, float] | None = None  # blend only: the weight of each model


# ============================================================================
# The step
# ============================================================================
def train(cfg: dict, sample: int | None = None, only: list[str] | None = None) -> None:
    """Train every model of the config; with `only`, train those and reload the others."""
    paths = get_paths(cfg)
    trained: dict[str, TrainedModel] = {}
    results: dict[str, dict] = {}  # model -> metrics

    # 1. Data, and the plan shown on the dashboard
    X, y = load_splits(cfg, sample)
    # the machine-learning models, in training order
    challengers = [*cfg["boosting"], *(name for name in OTHER_CHALLENGERS if name in cfg)]
    blended = [name for name in cfg.get("blend") or [] if name in ["scorecard", *challengers]]
    use_blend = len(blended) > 1
    retrain = set(only or ["scorecard", *challengers])
    emit("plan", models=["scorecard", *challengers, *(["blend"] if use_blend else [])])

    # 2. Scorecard
    with stage("scorecard"):
        if "scorecard" in retrain:
            trained["scorecard"] = train_scorecard(cfg, X, y, paths)
        else:
            trained["scorecard"] = reload("scorecard", X, paths)
        results["scorecard"] = evaluate_model("scorecard", trained["scorecard"], y, paths.reports)

    # 3. Challengers, one at a time
    for name in challengers:
        with stage(name):
            if name in retrain:
                trained[name] = train_challenger(name, new_challenger(name, cfg), X, y, paths)
            else:
                trained[name] = reload(name, X, paths)
            results[name] = evaluate_model(name, trained[name], y, paths.reports)
        gc.collect()  # the model is on disk; free its memory before the next one

    # 4. Blend
    if use_blend:
        with stage("blend"):
            trained["blend"] = blend({name: trained[name] for name in blended}, y["valid"])
            results["blend"] = evaluate_model("blend", trained["blend"], y, paths.reports)

    # 5. Comparison
    save_comparison(results, paths.reports)


# ============================================================================
# 2-4. Training
# ============================================================================
def train_scorecard(cfg: dict, X: dict, y: dict, paths) -> TrainedModel:
    start = time.time()
    on_progress = partial(progress, "scorecard", unit="characteristics binned")
    card = Scorecard(**cfg["scorecard"]).fit(X["train"], y["train"], on_progress)

    # The model, and the tables a risk analyst reviews
    joblib.dump(card, paths.models / "scorecard.joblib")
    card.points_table_.to_csv(paths.reports / "scorecard_points.csv", index=False)
    card.binner_.summary().to_csv(paths.reports / "woe_bins.csv", index=False)
    card.iv_.to_csv(paths.reports / "iv_table.csv")  # every candidate, kept or not

    return TrainedModel(
        pds=predict_every_split(card, X),
        n_inputs=len(card.features_),
        seconds=time.time() - start,
        importance=card.importance(),
        importance_label="Information Value",
    )


def new_challenger(name: str, cfg: dict):
    """An untrained challenger, set up from the config."""
    if name in BOOSTERS:
        return BOOSTERS[name](cfg["boosting"][name], cfg["early_stopping_rounds"], cfg["seed"])
    return OTHER_CHALLENGERS[name](cfg[name], cfg["seed"])


def train_challenger(name: str, model, X: dict, y: dict, paths) -> TrainedModel:
    """Fit on train, early-stopped on valid; the learning curve is saved and sent to the dashboard."""
    start = time.time()
    curve = []  # (iteration, valid AUC, valid log loss)

    def on_iteration(iteration: int, auc: float, logloss: float) -> None:
        curve.append((iteration, auc, logloss))
        report_iteration(name, iteration, auc, logloss)

    model.fit(X["train"], y["train"], X["valid"], y["valid"], on_iteration)

    joblib.dump(model, paths.models / f"{name}.joblib")
    importance = model.importance()
    importance.to_csv(paths.reports / f"importance_{name}.csv")
    if curve:  # the EBM reports none: each of its bags stops on its own
        columns = ["iteration", "auc", "logloss"]
        pd.DataFrame(curve, columns=columns).to_csv(paths.reports / f"curve_{name}.csv", index=False)

    return TrainedModel(
        pds=predict_every_split(model, X),
        n_inputs=len(model.features_),
        seconds=time.time() - start,
        importance=importance,
        importance_label="Share of importance",
        best_iteration=model.best_iteration_,
    )


def reload(name: str, X: dict, paths) -> TrainedModel:
    """A model saved by an earlier run, scored again on the same splits."""
    model = joblib.load(paths.models / f"{name}.joblib")
    previous = json.loads((paths.reports / "training_metrics.json").read_text())
    log.info("%s: reloaded from %s", name, paths.models)
    return TrainedModel(
        pds=predict_every_split(model, X),
        n_inputs=len(model.features_),
        seconds=previous[name]["seconds"],  # the training time of that run
        importance=model.importance(),
        importance_label="Information Value" if name == "scorecard" else "Share of importance",
        best_iteration=getattr(model, "best_iteration_", None),
    )


def blend(models: dict[str, TrainedModel], y_valid) -> TrainedModel:
    """Weighted sum of the models' log-odds, the weights fitted on validation (see models/blend.py)."""
    weights = fit_weights({name: m.pds["valid"] for name, m in models.items()}, y_valid)
    log.info("Blend weights: %s", ", ".join(f"{name} {w:+.2f}" for name, w in weights.items()))

    pds = {split: blended_pd({name: m.pds[split] for name, m in models.items()}, weights) for split in SPLITS}
    return TrainedModel(pds=pds, n_inputs=max(m.n_inputs for m in models.values()), weights=weights)


def predict_every_split(model, X: dict) -> dict[str, np.ndarray]:
    return {split: model.predict_proba(X[split]) for split in SPLITS}


def report_iteration(model: str, iteration: int, auc: float, logloss: float) -> None:
    """Send one point of a learning curve to the dashboard."""
    emit("iteration", model=model, iteration=iteration, auc=auc, logloss=logloss)


# ============================================================================
# 5. Evaluation and comparison
# ============================================================================
def evaluate_model(name: str, model: TrainedModel, y: dict, reports: Path) -> dict:
    """Metrics on every split, calibration table saved, results sent to the dashboard."""
    metrics = {split: evaluate(y[split], model.pds[split]) for split in SPLITS}
    calibration = calibration_table(y["valid"], model.pds["valid"])
    calibration.to_csv(reports / f"calibration_{name}.csv", index=False)

    result = {
        **metrics,
        "seconds": round(model.seconds, 1),
        "n_inputs": model.n_inputs,
        "best_iteration": model.best_iteration,
        "weights": model.weights,
    }
    emit(
        "model",
        model=name,
        **result,
        calibration=calibration.to_dict("records"),
        top_features=top_features(model),
        top_features_label=model.importance_label,
    )
    log.info(
        "%-9s valid AUC %.4f | test AUC %.4f | %.0f s",
        name,
        metrics["valid"]["auc"],
        metrics["test"]["auc"],
        model.seconds,
    )
    return result


def top_features(model: TrainedModel) -> list[dict]:
    if model.importance is None:
        return []
    return [{"feature": f, "value": v} for f, v in model.importance.head(TOP_FEATURES).items()]


def save_comparison(results: dict[str, dict], reports: Path) -> None:
    """training_metrics.json (everything) and model_comparison.csv (one row per model)."""
    (reports / "training_metrics.json").write_text(json.dumps(results, indent=2))

    rows = {}
    for name, r in results.items():
        row = {
            f"{split}_{metric}": r[split][metric]
            for split in ("valid", "test")
            for metric in ("auc", "gini", "ks", "brier", "ece")
        }
        row["train_auc"] = r["train"]["auc"]
        row["n_inputs"] = r["n_inputs"]
        rows[name] = row
    table = pd.DataFrame(rows).T.astype({"n_inputs": int})
    table.to_csv(reports / "model_comparison.csv")
    log.info("Model comparison:\n%s", table.round(4).to_string())


# ============================================================================
# Command line
# ============================================================================
def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=int, help="train on a stratified sample of N applicants")
    parser.add_argument("--only", nargs="+", metavar="MODEL", help="train these, reload the others")
    args = parser.parse_args()
    train(load_config(), args.sample, args.only)


if __name__ == "__main__":
    main()
