"""SHAP values add up to each model's log-odds; reason codes keep only the reasons that raise the PD."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from credit_scoring.explain.reason_codes import by_reason, reason_of, top_reasons
from credit_scoring.explain.shap_values import Contributions, blend_shap_values, shap_values
from credit_scoring.models.blend import to_log_odds
from credit_scoring.models.boosting import BOOSTERS
from credit_scoring.models.ebm import EBM
from credit_scoring.models.neural_net import missing_block_members
from credit_scoring.models.scorecard import Scorecard
from credit_scoring.models.tabm import TabMNet
from synthetic import make_data

BOOSTING_FAST = {
    "lightgbm": {"learning_rate": 0.1, "num_leaves": 7},
    "xgboost": {"learning_rate": 0.1, "max_depth": 3},
    "catboost": {"learning_rate": 0.1, "depth": 3},
}
TABM_FAST = {
    "k": 4,
    "n_blocks": 1,
    "d_block": 16,
    "dropout": 0.0,
    "lr": 0.01,
    "weight_decay": 3e-4,
    "batch_size": 256,
    "patience": 2,
}


@pytest.fixture(scope="module")
def data():
    X, y = make_data(4000, seed=0)
    X_valid, y_valid = make_data(1000, seed=1)
    return X, y, X_valid, y_valid


def log_odds_error(model, contributions: Contributions, X) -> np.ndarray:
    return np.abs(contributions.log_odds() - to_log_odds(model.predict_proba(X)))


# ============================================================================
# 1. SHAP values add up to the log-odds
# ============================================================================
@pytest.mark.parametrize("name", list(BOOSTERS))
def test_tree_shap_is_exact(data, name):
    X, y, X_valid, y_valid = data
    model = BOOSTERS[name](BOOSTING_FAST[name], early_stopping_rounds=20, seed=0).fit(X, y, X_valid, y_valid)
    shap = shap_values(model, X_valid, background=X)

    assert list(shap.values.columns) == ["x", "noise", "region"]
    assert log_odds_error(model, shap, X_valid).max() < 1e-4
    assert shap.values.abs().mean().idxmax() == "x"  # the feature that drives the default
    # measured from the average background applicant, like every model
    on_background = shap_values(model, X, background=X)
    np.testing.assert_allclose(on_background.values.mean(), 0, atol=1e-6)  # XGBoost: float32
    assert on_background.base == pytest.approx(to_log_odds(model.predict_proba(X)).mean(), abs=1e-4)


def test_ebm_terms_are_exact():
    X, y = make_data(3000, seed=0)
    model = EBM({"interactions": 1, "outer_bags": 2, "max_rounds": 300, "n_jobs": 1}, seed=0).fit(X, y)
    shap = shap_values(model, X.head(500), background=X)

    assert log_odds_error(model, shap, X.head(500)).max() < 1e-6  # a pair's term is split, not lost


def test_scorecard_shap_is_exact_and_centred(data):
    X, y, X_valid, _ = data
    card = Scorecard(min_iv=0.02, max_correlation=0.7).fit(X, y)
    shap = shap_values(card, X_valid, background=X)

    assert log_odds_error(card, shap, X_valid).max() < 1e-6
    # measured from the average applicant of the background: mean value 0 there
    np.testing.assert_allclose(shap_values(card, X, background=X).values.mean(), 0, atol=1e-9)


def test_tabm_integrated_gradients_nearly_add_up(data):
    X, y, X_valid, y_valid = data
    model = TabMNet(TABM_FAST, seed=0).fit(X, y, X_valid, y_valid)
    blocks = missing_block_members(X[model.inputs_.numeric_])
    shap = shap_values(model, X_valid.head(300), background=X, blocks=blocks)

    assert log_odds_error(model, shap, X_valid.head(300)).mean() < 0.05  # an estimate
    assert shap.values.abs().mean().idxmax() == "x"


def test_blend_shap_values_are_the_weighted_sum():
    index = pd.Index([1, 2], name="SK_ID_CURR")
    a = Contributions(-2.0, pd.DataFrame({"x": [0.5, -0.5]}, index=index))
    b = Contributions(-3.0, pd.DataFrame({"x": [1.0, 0.0], "y": [0.2, 0.2]}, index=index))
    blend = blend_shap_values({"a": a, "b": b}, {"a": -0.5, "b": 1.5}, ["x", "y"])

    assert blend.base == pytest.approx(-0.5 * -2.0 + 1.5 * -3.0)
    np.testing.assert_allclose(blend.values["x"], [1.25, 0.25])
    np.testing.assert_allclose(blend.values["y"], [0.3, 0.3])  # model a lacks y: it counts 0
    np.testing.assert_allclose(blend.log_odds(), -0.5 * a.log_odds() + 1.5 * b.log_odds())


# ============================================================================
# 2. Reason codes
# ============================================================================
def test_every_feature_belongs_to_exactly_one_reason():
    found = reason_of(["EXT_SOURCE_1", "INST_LATE_COUNT", "AGE_YEARS", "SOCIAL_CIRCLE_DEFAULT_RATE"])
    assert found == {
        "EXT_SOURCE_1": "External credit scores",
        "INST_LATE_COUNT": "Late or missed payments",
        "AGE_YEARS": "Age",
        "SOCIAL_CIRCLE_DEFAULT_RATE": "Social circle",
    }
    with pytest.raises(ValueError, match="exactly one reason"):
        reason_of(["A_NEW_FEATURE"])


def test_reasons_add_up_and_only_those_that_raise_the_pd_count():
    values = pd.DataFrame(
        {
            "EXT_SOURCE_1": [0.8, -0.3],
            "EXT_SOURCE_2": [0.2, -0.1],
            "AGE_YEARS": [0.3, 0.4],
            "CNT_CHILDREN": [-0.1, 0.0],
        }
    )
    reasons = by_reason(values)
    assert reasons.loc[0, "External credit scores"] == pytest.approx(1.0)  # summed over its features
    np.testing.assert_allclose(reasons.sum(axis=1), values.sum(axis=1))  # still adds up

    codes = top_reasons(reasons, n=2)
    assert codes.loc[0, ["reason_1", "reason_2"]].tolist() == ["External credit scores", "Age"]
    assert codes.loc[1, "reason_1"] == "Age" and pd.isna(codes.loc[1, "reason_2"])  # nothing else raises it
    assert np.isnan(codes.loc[1, "contribution_2"])


def test_blend_shap_values_follow_the_cap_on_extreme_pds():
    """A PD of 1e-37 enters the blend as 1e-6: its SHAP values must shrink to match."""
    index = pd.Index([1, 2])
    extreme = Contributions(-3.0, pd.DataFrame({"x": [-60.0, 1.0], "y": [-20.0, 0.0]}, index=index))
    blend = blend_shap_values({"m": extreme}, {"m": 1.0}, ["x", "y"])

    np.testing.assert_allclose(blend.log_odds(), to_log_odds(expit(extreme.log_odds())))
    np.testing.assert_allclose(blend.values.loc[1, "x"] / blend.values.loc[1, "y"], 3.0)  # same shares
    np.testing.assert_allclose(blend.values.loc[2], extreme.values.loc[2])  # an ordinary PD is untouched
