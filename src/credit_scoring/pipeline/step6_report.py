"""Step 6: the figures, table and numbers of the results report (report/generated/).

1. Test-split PDs of every saved model, and of the blend with its saved weights,
   checked against the metrics recorded at training time.
2. Statistics: bootstrap confidence intervals of the AUC (paired between models),
   approval-rate trade-off, scorecard points.
3. Figures: PDF for the LaTeX report, PNG for the README.
4. LaTeX: every number quoted in the text, as \\R{key}, and the rows of the results
   table, as \\ResultsRows, so the report cannot drift from the models.

    python -m credit_scoring.pipeline.step6_report
    make report        # this step, then report/report.pdf
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from credit_scoring.config import get_paths, load_config, setup_logging
from credit_scoring.datasets import load_splits
from credit_scoring.evaluation import figures
from credit_scoring.evaluation.metrics import approval_curve, bootstrap_auc, calibration_table
from credit_scoring.models.blend import weighted_mean

log = logging.getLogger(__name__)

APPROVAL_RATES = np.linspace(0.5, 1.0, 101)
MARK_APPROVAL = 0.80  # the approval rate discussed in the text
N_RESAMPLES = 1000  # bootstrap resamples of the test split
COMPARED = ("scorecard", "blend")  # the two models of the decision figure


# ============================================================================
# The step
# ============================================================================
def build_report(cfg: dict) -> None:
    paths = get_paths(cfg)
    out = paths.latex / "generated"
    out.mkdir(exist_ok=True)
    metrics = json.loads((paths.reports / "training_metrics.json").read_text())

    # 1. Test PDs of every model
    X, y = load_splits(cfg)
    y_test = y["test"].to_numpy()
    models = {name: joblib.load(paths.models / f"{name}.joblib") for name in metrics if name != "blend"}
    pds = {name: model.predict_proba(X["test"]) for name, model in models.items()}
    pds["blend"] = weighted_mean(pds, metrics["blend"]["weights"])
    check_against_training(pds, y_test, metrics)

    # 2. Statistics
    log.info("Bootstrap: %d resamples of %s test applicants", N_RESAMPLES, f"{len(y_test):,}")
    aucs = bootstrap_auc(y_test, pds, N_RESAMPLES, cfg["seed"])
    bad_rates = {name: approval_curve(y_test, pds[name], APPROVAL_RATES) for name in COMPARED}
    calibration = {name: calibration_table(y_test, pds[name]) for name in COMPARED}
    card = models["scorecard"]
    scores = card.score(X["test"])

    # 3. Figures
    figures.save(
        figures.decision_figure(APPROVAL_RATES, bad_rates, calibration, MARK_APPROVAL), out / "decision"
    )
    curves = learning_curves(paths.logs / "events.jsonl")
    kept = {name: metrics[name]["best_iteration"] for name in curves}
    figures.save(figures.learning_curves_figure(curves, kept), out / "learning_curves")
    ks = metrics["scorecard"]["test"]["ks"]
    figures.save(figures.scorecard_figure(scores, y_test == 1, ks, card.importance()), out / "scorecard")

    # 4. LaTeX: the numbers of the text, and the rows of the results table
    numbers = report_numbers(metrics, pds, aucs, bad_rates, y_test, card)
    latex = as_latex_macros(numbers) + f"\\newcommand{{\\ResultsRows}}{{%\n{results_rows(metrics, aucs)}}}\n"
    (out / "numbers.tex").write_text(latex)
    log.info("Report material written to %s (%d numbers)", out, len(numbers))


# ============================================================================
# 1-2. Data for the figures
# ============================================================================
def check_against_training(pds: dict, y_test: np.ndarray, metrics: dict) -> None:
    """The saved models must give the test AUC recorded at training time."""
    for name, pd_ in pds.items():
        recorded = metrics[name]["test"]["auc"]
        if not np.isclose(roc_auc_score(y_test, pd_), recorded, rtol=0, atol=1e-9):
            raise RuntimeError(f"{name}: the saved model does not match training_metrics.json")


def learning_curves(events_path: Path) -> dict[str, pd.DataFrame]:
    """Validation log loss of each model as it grew, from the last training run's events."""
    with open(events_path, encoding="utf-8") as f:
        events = [json.loads(line) for line in f]
    start = max(i for i, event in enumerate(events) if event["type"] == "plan")  # the last training
    points = pd.DataFrame([e for e in events[start:] if e["type"] == "iteration"])
    return {name: group[["iteration", "logloss"]] for name, group in points.groupby("model", sort=False)}


# ============================================================================
# 4. Numbers and table for LaTeX
# ============================================================================
def report_numbers(
    metrics: dict, pds: dict, aucs: pd.DataFrame, bad_rates: dict, y_test, card
) -> dict[str, str]:
    """Every number the text quotes, formatted, by key (\\R{blend.auc} in the report)."""
    challengers = [name for name in metrics if name not in ("scorecard", "blend")]
    best_single = max(challengers, key=lambda name: metrics[name]["valid"]["auc"])  # chosen on validation
    numbers = {
        "data.train": f"{metrics['scorecard']['train']['n']:,}",
        "data.valid": f"{metrics['scorecard']['valid']['n']:,}",
        "data.test": f"{len(y_test):,}",
        "data.default_rate": percent(y_test.mean()),
        "data.inputs": str(metrics["lightgbm"]["n_inputs"]),
        "scorecard.characteristics": str(len(card.features_)),
        "best_single": figures.NAMES[best_single],
        "bootstrap.resamples": f"{N_RESAMPLES:,}",
    }

    for name, m in metrics.items():
        lo, hi = aucs[name].quantile([0.025, 0.975])
        numbers |= {
            f"{name}.auc": f"{m['test']['auc']:.3f}",
            f"{name}.auc_ci": f"{lo:.3f}--{hi:.3f}",
            f"{name}.gini": f"{m['test']['gini']:.3f}",
            f"{name}.ks": f"{m['test']['ks']:.3f}",
            f"{name}.ece": f"{m['test']['ece']:.4f}",
            f"{name}.hl_p": p_value(m["test"]["hosmer_lemeshow_p"]),
            f"{name}.gap": fixed(m["train"]["auc"] - m["valid"]["auc"], 3),
            f"{name}.kept": f"{m['best_iteration']:,}" if m.get("best_iteration") else "--",
        }
    for name, weight in metrics["blend"]["weights"].items():
        numbers[f"weight.{name}"] = percent(weight, 0)
    if "neural_net" in pds:  # how much the network's PDs move with the blend's
        numbers["neural_net.corr_blend"] = f"{np.corrcoef(pds['neural_net'], pds['blend'])[0, 1]:.2f}"

    gini_gain = metrics["blend"]["test"]["gini"] - metrics["scorecard"]["test"]["gini"]
    numbers["delta.gini_points"] = f"{100 * gini_gain:.1f}"

    # Paired differences of AUC: the blend against the scorecard and the best single model
    for label, other in [("scorecard", "scorecard"), ("best", best_single)]:
        difference = aucs["blend"] - aucs[other]
        lo, hi = difference.quantile([0.025, 0.975])
        # four decimals: the table rounds AUC to three, so a third-decimal difference would mislead
        numbers[f"delta.{label}"] = f"{metrics['blend']['test']['auc'] - metrics[other]['test']['auc']:+.4f}"
        numbers[f"delta.{label}_ci"] = f"{lo:+.4f} to {hi:+.4f}"

    # Approval trade-off at MARK_APPROVAL
    i = int(np.argmin(np.abs(APPROVAL_RATES - MARK_APPROVAL)))
    n_defaults = y_test.sum()
    n_approved = round(MARK_APPROVAL * len(y_test))
    for name, rates in bad_rates.items():
        numbers[f"approval.{name}.bad_rate"] = percent(rates[i], 2)
        numbers[f"approval.{name}.refused_defaults"] = percent(1 - rates[i] * n_approved / n_defaults, 0)
    numbers["approval.rate"] = percent(MARK_APPROVAL, 0)
    shown = {name: round(rates[i], 4) for name, rates in bad_rates.items()}  # as printed in the text
    numbers["approval.reduction"] = percent(1 - shown["blend"] / shown["scorecard"], 0)
    return numbers


def results_rows(metrics: dict, aucs: pd.DataFrame) -> str:
    """Rows of the results table, one per model; the best value of each column in bold."""
    columns = {  # header -> (value of a model, format, +1 higher is better / -1 lower)
        "auc": (lambda m: m["test"]["auc"], "{:.3f}", +1),
        "gini": (lambda m: m["test"]["gini"], "{:.3f}", +1),
        "ks": (lambda m: m["test"]["ks"], "{:.3f}", +1),
        "brier": (lambda m: m["test"]["brier"], "{:.4f}", -1),
        "ece": (lambda m: m["test"]["ece"], "{:.4f}", -1),
        "gap": (lambda m: m["train"]["auc"] - m["valid"]["auc"], "{:.3f}", 0),  # 0: closest to zero
    }
    choose = {+1: max, -1: min, 0: lambda values: min(values, key=abs)}
    best = {  # compared as printed, so that ties are all in bold
        key: fixed(choose[better](float(fmt.format(value(m))) for m in metrics.values()), fmt)
        for key, (value, fmt, better) in columns.items()
    }
    rows = []
    for name, m in metrics.items():
        lo, hi = aucs[name].quantile([0.025, 0.975])
        cells = [figures.NAMES[name]]
        for key, (value, fmt, _) in columns.items():
            text = fixed(value(m), fmt)
            cells.append(rf"\textbf{{{text}}}" if text == best[key] else text)
            if key == "auc":
                cells.append(f"{lo:.3f}--{hi:.3f}")
        cells.append(str(m["n_inputs"]))
        rows.append(" & ".join(cells) + r" \\")
    return "\n".join(rows) + "\n"


def as_latex_macros(numbers: dict[str, str]) -> str:
    lines = ["% Written by credit_scoring.pipeline.step6_report: do not edit."]
    lines += [rf"\expandafter\def\csname r@{key}\endcsname{{{value}}}" for key, value in numbers.items()]
    return "\n".join(lines) + "\n"


def percent(share: float, digits: int = 1) -> str:
    return f"{100 * share:.{digits}f}\\%"


def fixed(value: float, fmt: str | int) -> str:
    """Formatted number, with '-0.000' written as '0.000'; fmt is a format or a number of digits."""
    text = (f"{{:.{fmt}f}}" if isinstance(fmt, int) else fmt).format(value)
    return text.lstrip("-") if float(text) == 0 else text


def p_value(p: float) -> str:
    return "$<$\\,0.01" if p < 0.01 else f"{p:.2f}"


# ============================================================================
# Command line
# ============================================================================
def main() -> None:
    setup_logging()
    build_report(load_config())


if __name__ == "__main__":
    main()
