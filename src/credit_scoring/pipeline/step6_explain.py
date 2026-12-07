"""Step 6: SHAP values and reason codes for every test applicant.

1. SHAP values of each model in the blend for the test applicants, measured from a background
   of training applicants (explain/shap_values.py). The blend's are the weighted sum of theirs.
2. Checks: base + SHAP values must give back each model's log-odds (exactly, except for
   TabM's estimate), and the blend's reasons must not hang on the reference applicants drawn
   for TabM.
3. Reasons: SHAP values summed over the features of each reason (explain/reason_codes.py).
4. Reason codes of the blend's decisions, at the approval rate of the config, in scorecard points.

    python -m credit_scoring.pipeline.step6_explain
    make explain

Outputs, in artifacts/reports/:
    reasons_<model>.parquet   test applicants x reasons, in log-odds, for each model and the blend
    reason_codes.csv          per test applicant: blend PD, decision, four reasons and their points
    explain_checks.json       how far each model's SHAP values are from its log-odds; stability
"""

from __future__ import annotations

import json
import logging
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit

from credit_scoring.config import get_paths, load_config, setup_logging
from credit_scoring.datasets import load_splits
from credit_scoring.evaluation.metrics import approved
from credit_scoring.explain.reason_codes import N_REASONS, by_reason, top_reasons
from credit_scoring.explain.shap_values import BACKGROUND, Contributions, blend_shap_values, shap_values
from credit_scoring.models.blend import blended_pd
from credit_scoring.models.neural_net import missing_block_members
from credit_scoring.models.tabm import TabMNet

log = logging.getLogger(__name__)

STABILITY_SAMPLE = 2_000  # test applicants explained again, with other reference applicants for TabM
ESTIMATED = ("tabm",)  # models whose SHAP values are estimated; the others' must be exact
EXACT = 1e-3  # the largest error on the log-odds allowed for an exact method


# ============================================================================
# The step
# ============================================================================
def explain(cfg: dict) -> None:
    paths = get_paths(cfg)
    weights = json.loads((paths.reports / "training_metrics.json").read_text())["blend"]["weights"]

    # 1. SHAP values of each model in the blend, then of the blend
    X, _ = load_splits(cfg)
    test = X["test"]
    background = X["train"].sample(BACKGROUND, random_state=cfg["seed"])
    models = {name: joblib.load(paths.models / f"{name}.joblib") for name in weights}
    blocks = missing_block_members(X["train"][models["tabm"].inputs_.numeric_]) if "tabm" in models else {}
    del X  # the training applicants are no longer needed

    shap, pds, checks = {}, {}, {}
    for name, model in models.items():
        start = time.time()
        shap[name] = explain_model(model, test, background, blocks, cfg["seed"])
        pds[name] = model.predict_proba(test)
        checks[name] = additivity(shap[name], pds[name]) | {"seconds": round(time.time() - start)}
        log.info(
            "%-9s SHAP values in %.0f s, largest error %.1e",
            name,
            time.time() - start,
            checks[name]["max_error"],
        )
    blend = blend_shap_values(shap, weights, list(test.columns))
    checks["blend"] = additivity(blend, blended_pd(pds, weights))

    # 2. Checks
    inexact = [name for name in models if name not in ESTIMATED and checks[name]["max_error"] > EXACT]
    if inexact:
        raise RuntimeError(f"SHAP values do not add up to the log-odds for {inexact}")
    if "tabm" in models:
        tabm = (models["tabm"], shap["tabm"])
        checks["blend"]["same_first_reason"] = stability(
            *tabm, test, background, blocks, blend, weights, cfg["seed"]
        )

    # 3. Reasons of every model, and of the blend
    reasons = {
        name: by_reason(contributions.values) for name, contributions in {**shap, "blend": blend}.items()
    }
    for name, table in reasons.items():
        table.astype("float32").to_parquet(paths.reports / f"reasons_{name}.parquet")

    # 4. Reason codes of the blend's decisions
    points_per_log_odds = models["scorecard"].factor  # 20 points double the odds
    blend_pd = blended_pd(pds, weights)
    codes = reason_code_table(reasons["blend"], blend_pd, cfg["approval_rate"], points_per_log_odds)
    codes.to_csv(paths.reports / "reason_codes.csv")
    (paths.reports / "explain_checks.json").write_text(json.dumps(checks, indent=2))
    log.info("Reason codes of %s test applicants written to %s", f"{len(codes):,}", paths.reports)


# ============================================================================
# 1-2. SHAP values and their checks
# ============================================================================
def explain_model(model, X, background, blocks, seed: int, **options) -> Contributions:
    """SHAP values of one model, kept in float32 (seven models of 46,000 x 179 values)."""
    tabm_inputs = {"blocks": blocks, "seed": seed, **options} if isinstance(model, TabMNet) else {}
    contributions = shap_values(model, X, background, **tabm_inputs)
    return Contributions(contributions.base, contributions.values.astype(np.float32))


def additivity(contributions: Contributions, pd_: np.ndarray) -> dict:
    """How far base + SHAP values are from the model's own log-odds (not capped), for each applicant."""
    error = np.abs(contributions.log_odds() - logit(pd_))
    return {"base": contributions.base, "max_error": float(error.max()), "mean_error": float(error.mean())}


def stability(
    tabm, tabm_shap: Contributions, test, background, blocks, blend: Contributions, weights: dict, seed: int
) -> float:
    """Share of the blend's first reasons that stay the same when TabM's references are drawn again."""
    sample = test.iloc[:STABILITY_SAMPLE]
    other = explain_model(tabm, sample, background, blocks, seed + 1).values  # other references
    redrawn = blend.values.loc[sample.index] + weights["tabm"] * (other - tabm_shap.values.loc[sample.index])
    now = top_reasons(by_reason(blend.values.loc[sample.index]), n=1)["reason_1"]
    then = top_reasons(by_reason(redrawn), n=1)["reason_1"]
    return float((now == then).mean())


# ============================================================================
# 4. Reason codes
# ============================================================================
def reason_code_table(
    reasons: pd.DataFrame, pd_: np.ndarray, approval_rate: float, points_per_log_odds: float
) -> pd.DataFrame:
    """One row per applicant: PD, decision, and the reasons that cost the most scorecard points."""
    codes = top_reasons(reasons)
    table = pd.DataFrame(
        {"pd": pd_.round(5), "decision": np.where(approved(pd_, approval_rate), "approved", "refused")},
        index=reasons.index,
    )
    for i in range(1, N_REASONS + 1):
        table[f"reason_{i}"] = codes[f"reason_{i}"]
        table[f"points_{i}"] = (codes[f"contribution_{i}"] * points_per_log_odds).round(1)  # points lost
    return table


# ============================================================================
# Command line
# ============================================================================
def main() -> None:
    setup_logging()
    explain(load_config())


if __name__ == "__main__":
    main()
