"""Step 7: the figures, table and numbers of the results report (report/generated/).

1. Test-split PDs of every saved model, and of the blend with its saved weights,
   checked against the metrics recorded at training time; the reasons of step 6.
2. Statistics: bootstrap confidence intervals of the AUC (paired between models),
   approval-rate trade-off, scorecard points.
3. Figures: PDF for the LaTeX report, PNG for the README.
4. LaTeX: every number quoted in the text, as \\R{key}, and the rows of the results
   table, as \\ResultsRows, so the report cannot drift from the models.

    python -m credit_scoring.pipeline.step7_report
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
from credit_scoring.evaluation.metrics import approval_curve, approved, bootstrap_auc, calibration_table
from credit_scoring.explain.reason_codes import N_REASONS, REASONS, SENSITIVE, reason_of, top_reasons
from credit_scoring.explain.shap_values import BACKGROUND, REFERENCES, STEPS
from credit_scoring.models.blend import blended_pd

log = logging.getLogger(__name__)

APPROVAL_RATES = np.linspace(0.5, 1.0, 101)
N_RESAMPLES = 1000  # bootstrap resamples of the test split
COMPARED = ("scorecard", "ebm", "blend")  # the decision figure: two readable models and the blend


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
    pds["blend"] = blended_pd(pds, metrics["blend"]["weights"])
    check_against_training(pds, y_test, metrics)
    mark = cfg["approval_rate"]  # the approval rate discussed in the text
    reasons = {name: pd.read_parquet(paths.reports / f"reasons_{name}.parquet") for name in COMPARED}
    if not all(table.index.equals(X["test"].index) for table in reasons.values()):
        raise RuntimeError("The reasons of step 6 are not for these test applicants: run make explain")
    explain_checks = json.loads((paths.reports / "explain_checks.json").read_text())

    # 2. Statistics
    log.info("Bootstrap: %d resamples of %s test applicants", N_RESAMPLES, f"{len(y_test):,}")
    aucs = bootstrap_auc(y_test, pds, N_RESAMPLES, cfg["seed"])
    bad_rates = {name: approval_curve(y_test, pds[name], APPROVAL_RATES) for name in COMPARED}
    calibration = {name: calibration_table(y_test, pds[name]) for name in COMPARED}
    card = models["scorecard"]
    scores = card.score(X["test"])
    refused = {name: ~approved(pds[name], mark) for name in COMPARED}
    weight, first_reason = reason_tables(reasons, refused, card.factor)

    # 3. Figures
    figures.save(figures.decision_figure(APPROVAL_RATES, bad_rates, calibration, mark), out / "decision")
    curves = learning_curves(paths.reports, metrics)
    kept = {name: metrics[name]["best_iteration"] for name in curves}
    figures.save(figures.learning_curves_figure(curves, kept), out / "learning_curves")
    ks = metrics["scorecard"]["test"]["ks"]
    figures.save(figures.scorecard_figure(scores, y_test == 1, ks, card.importance()), out / "scorecard")
    figures.save(figures.reasons_figure(weight, first_reason), out / "reasons")

    # 4. LaTeX: the numbers of the text, and the rows of the results table
    numbers = report_numbers(metrics, pds, aucs, bad_rates, y_test, card, mark)
    numbers |= reason_numbers(reasons, refused, first_reason, explain_checks, card.factor)
    example, example_rows = example_applicant(reasons, pds, refused, card.factor)
    numbers |= example
    # The EBM's value for a missing annuity, which slid to -62 log-odds before reg_lambda
    # (configs/config.yaml), and the lowest of all its other values, for scale. In log-odds;
    # bin 0 of a term holds its missing values.
    ebm = models["ebm"].model_
    annuity = ebm.term_names_.index("ANNUITY_TO_CREDIT")
    others = [np.delete(s.ravel(), 0) if t == annuity else s.ravel() for t, s in enumerate(ebm.term_scores_)]
    numbers["ebm.missing_annuity"] = fixed(ebm.term_scores_[annuity][0], 1).replace("-", "$-$")
    numbers["ebm.lowest_other"] = fixed(min(o.min() for o in others), 1).replace("-", "$-$")
    on_card = reason_of(card.features_).values()  # the reason of each characteristic on the card
    numbers["reasons.card_heaviest"] = str(sum(reason == weight.index[0] for reason in on_card))
    latex = as_latex_macros(numbers)
    latex += f"\\newcommand{{\\ResultsRows}}{{%\n{results_rows(metrics, aucs)}}}\n"
    latex += f"\\newcommand{{\\ExampleRows}}{{%\n{example_rows}}}\n"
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


def learning_curves(reports: Path, metrics: dict) -> dict[str, pd.DataFrame]:
    """Validation log loss of each model as it grew, saved by the training step."""
    files = {name: reports / f"curve_{name}.csv" for name in metrics}
    return {name: pd.read_csv(file) for name, file in files.items() if file.exists()}


# ============================================================================
# 4. Numbers and table for LaTeX
# ============================================================================
def report_numbers(
    metrics: dict, pds: dict, aucs: pd.DataFrame, bad_rates: dict, y_test, card, mark: float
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
            f"{name}.minutes": f"{m['seconds'] / 60:.0f}",
        }
    # The boosting models: how far apart they are, and how many trees they keep in all
    boosting = [name for name in metrics if name in figures.BOOSTING]
    test_aucs = [metrics[name]["test"]["auc"] for name in boosting]
    numbers["boosting.spread"] = f"{max(test_aucs) - min(test_aucs):.4f}"
    numbers["boosting.trees"] = f"{sum(metrics[name]['best_iteration'] for name in boosting):,}"
    # Overfitting to validation, through early stopping and the other choices made on it
    valid_test = max(abs(m["valid"]["auc"] - m["test"]["auc"]) for m in metrics.values())
    numbers["max_valid_test_gap"] = f"{valid_test:.4f}"
    weights = metrics["blend"]["weights"]  # of each model's log-odds; the scorecard's is negative
    for name, weight in weights.items():
        numbers[f"weight.{name}"] = fixed(weight, 2).replace("-", "$-$")
    numbers["weight.challengers"] = fixed(sum(w for name, w in weights.items() if name != "scorecard"), 2)
    boosting_weights = [weights[name] for name in boosting if name in weights]
    numbers["weight.boosting"] = f"{min(boosting_weights):.2f} to {max(boosting_weights):.2f}"
    for name in challengers:  # how closely each model's PDs move with the blend's
        numbers[f"{name}.corr_blend"] = f"{np.corrcoef(pds[name], pds['blend'])[0, 1]:.2f}"

    gini_gain = metrics["blend"]["test"]["gini"] - metrics["scorecard"]["test"]["gini"]
    numbers["delta.gini_points"] = f"{100 * gini_gain:.1f}"

    # Paired differences of AUC (model - other), with their bootstrap intervals
    pairs = {
        "scorecard": ("blend", "scorecard"),
        "best": ("blend", best_single),
        "ebm_scorecard": ("ebm", "scorecard"),
        "blend_ebm": ("blend", "ebm"),
    }
    for label, (model, other) in pairs.items():
        if model in pds and other in pds:
            lo, hi = (aucs[model] - aucs[other]).quantile([0.025, 0.975])
            # four decimals: the table rounds AUC to three, so a third-decimal difference would mislead
            gain = metrics[model]["test"]["auc"] - metrics[other]["test"]["auc"]
            numbers[f"delta.{label}"] = f"{gain:+.4f}"
            numbers[f"delta.{label}_ci"] = f"{lo:+.4f} to {hi:+.4f}"

    # Approval trade-off at the marked approval rate
    i = int(np.argmin(np.abs(APPROVAL_RATES - mark)))
    n_defaults = y_test.sum()
    n_approved = round(mark * len(y_test))
    for name, rates in bad_rates.items():
        numbers[f"approval.{name}.bad_rate"] = percent(rates[i], 2)
        numbers[f"approval.{name}.refused_defaults"] = percent(1 - rates[i] * n_approved / n_defaults, 0)
    numbers["approval.rate"] = percent(mark, 0)
    shown = {name: round(rates[i], 4) for name, rates in bad_rates.items()}  # as printed in the text
    for name in shown:  # fewer defaults among the approved than with the scorecard
        numbers[f"approval.{name}.reduction"] = percent(1 - shown[name] / shown["scorecard"], 0)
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


# ============================================================================
# 5. Reasons for the decisions
# ============================================================================
def reason_tables(reasons: dict, refused: dict, points: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reasons x models: the weight of each reason (mean absolute points over every applicant),
    and the share of each model's refusals it heads. The blend's heaviest reason first."""
    weight = pd.DataFrame({name: table.abs().mean() * points for name, table in reasons.items()})
    weight = weight.sort_values("blend", ascending=False)
    heads = {
        name: top_reasons(table[refused[name]], n=1)["reason_1"].value_counts(normalize=True)
        for name, table in reasons.items()
    }
    return weight, pd.DataFrame(heads).reindex(weight.index).fillna(0.0)


def reason_numbers(reasons: dict, refused: dict, first: pd.DataFrame, checks: dict, points: float) -> dict:
    """The numbers of the reasons section: method, checks, main reasons, agreement, sensitive reasons."""
    codes = {name: top_reasons(table) for name, table in reasons.items()}
    four = [f"reason_{i}" for i in range(1, N_REASONS + 1)]
    exact = max(c["max_error"] for name, c in checks.items() if name not in ("tabm", "blend"))
    numbers = {
        "reasons.n": str(len(REASONS)),
        "reasons.background": f"{BACKGROUND:,}",
        "reasons.references": str(REFERENCES),
        "reasons.steps": str(STEPS),
        "reasons.exact_error": f"$10^{{{int(np.ceil(np.log10(exact)))}}}$",
        "reasons.tabm_error": f"{checks['tabm']['mean_error'] * points:.1f}",  # in points
        "reasons.blend_error": f"{checks['blend']['mean_error'] * points:.2f}",
        "reasons.stability": percent(checks["blend"]["same_first_reason"], 0),
    }
    numbers["reasons.heaviest"] = first.index[0].lower()  # the rows are in the blend's order of weight
    # The two reasons that head most of the blend's refusals
    for rank, reason in zip(("first", "second"), first["blend"].nlargest(2).index, strict=True):
        numbers[f"reasons.{rank}"] = reason.lower()
        for name in reasons:
            numbers[f"reasons.{rank}.{name}"] = percent(first.loc[reason, name], 0)
    # Agreement of the readable models with the blend, on the applicants both refuse
    for name in ("ebm", "scorecard"):
        both = refused["blend"] & refused[name]
        blend_first = codes["blend"].loc[both, "reason_1"]
        theirs = codes[name].loc[both]
        numbers[f"agree.{name}.both"] = percent(both.sum() / refused["blend"].sum(), 0)
        numbers[f"agree.{name}.first"] = percent((blend_first == theirs["reason_1"]).mean(), 0)
        numbers[f"agree.{name}.four"] = percent(theirs[four].eq(blend_first, axis=0).any(axis=1).mean(), 0)
    # Sensitive reasons among the four given to refused applicants
    for name, table in codes.items():
        for reason in SENSITIVE:
            share = table.loc[refused[name], four].eq(reason).any(axis=1).mean()
            numbers[f"sensitive.{name}.{reason.split()[0].lower()}"] = percent(share, 0)
    return numbers


def example_applicant(reasons: dict, pds: dict, refused: dict, points: float) -> tuple[dict, str]:
    """An applicant all three models refuse (the median blend PD among them): PDs and reason rows."""
    candidates = np.flatnonzero(np.logical_and.reduce([refused[name] for name in COMPARED]))
    pick = candidates[np.argsort(pds["blend"][candidates])[len(candidates) // 2]]
    codes = {name: top_reasons(table.iloc[[pick]]).iloc[0] for name, table in reasons.items()}

    numbers = {"example.id": str(reasons["blend"].index[pick])}
    numbers |= {f"example.{name}.pd": percent(pds[name][pick]) for name in COMPARED}
    rows = []
    for i in range(1, N_REASONS + 1):
        cells = [str(i)]
        for name in COMPARED:
            reason, value = codes[name][f"reason_{i}"], codes[name][f"contribution_{i}"]
            cells.append("--" if pd.isna(reason) else f"{reason} ({value * points:.0f})")
        rows.append(" & ".join(cells) + r" \\")
    return numbers, "\n".join(rows) + "\n"


def as_latex_macros(numbers: dict[str, str]) -> str:
    lines = ["% Written by credit_scoring.pipeline.step7_report: do not edit."]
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
