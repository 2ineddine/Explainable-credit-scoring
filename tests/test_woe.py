"""WoE binning: bins must respect the coarse-classing rules."""

import numpy as np
import pandas as pd
import pytest

from credit_scoring.models.woe import OTHER, WoEBinner


@pytest.fixture
def risky_when_high():
    """x in [0, 1]; the default probability rises with x."""
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 20_000)
    y = (rng.uniform(0, 1, x.size) < 0.02 + 0.2 * x).astype(int)
    return pd.DataFrame({"x": x}), y


def test_numeric_bins_follow_the_rules(risky_when_high):
    X, y = risky_when_high
    binner = WoEBinner(max_bins=5, min_bin_share=0.05).fit(X, y)
    table = binner.bins_["x"].table()

    assert 2 <= len(table) <= 5
    assert (table["share"] >= 0.05).all()
    assert table["event_rate"].is_monotonic_increasing  # riskier as x grows
    assert table["woe"].is_monotonic_decreasing  # WoE = ln(%good/%bad) falls with risk
    assert binner.iv_["x"] > 0.1


def test_frequent_missing_values_get_their_own_bin(risky_when_high):
    X, y = risky_when_high
    X = X.copy()
    X.loc[X.index[:4000], "x"] = np.nan  # 20% missing
    fb = WoEBinner().fit(X, y).bins_["x"]

    assert fb.has_missing_bin
    assert fb.table()["bin"].iloc[-1] == "Missing"


def test_rare_missing_values_join_the_closest_bin(risky_when_high):
    X, y = risky_when_high
    X = X.copy()
    X.loc[X.index[:50], "x"] = np.nan  # 0.25% missing, below min_bin_share
    fb = WoEBinner(min_bin_share=0.05).fit(X, y).bins_["x"]

    assert not fb.has_missing_bin
    assert fb.missing_merged_into is not None
    assert fb.missing_woe == fb.woe[fb.missing_merged_into]


def test_transform_maps_values_to_their_bin_woe(risky_when_high):
    X, y = risky_when_high
    binner = WoEBinner().fit(X, y)
    fb = binner.bins_["x"]
    new = pd.DataFrame({"x": [-10.0, 0.5, 10.0, np.nan]})
    woe = binner.transform(new)["x"].to_numpy()

    assert woe[0] == pytest.approx(fb.woe[0])  # below the range -> first bin
    assert woe[2] == pytest.approx(fb.woe[-1])  # above the range -> last bin
    assert woe[3] == pytest.approx(0.0)  # no missing in training -> neutral


def test_categorical_rare_and_unseen_categories():
    rng = np.random.default_rng(1)
    categories = rng.choice(["A", "B", "C", "rare"], size=10_000, p=[0.5, 0.3, 0.198, 0.002])
    bad_rate = pd.Series(categories).map({"A": 0.05, "B": 0.10, "C": 0.20, "rare": 0.5}).to_numpy()
    y = (rng.uniform(size=categories.size) < bad_rate).astype(int)
    X = pd.DataFrame({"cat": categories})

    binner = WoEBinner(min_bin_share=0.05, min_category_share=0.005).fit(X, y)
    fb = binner.bins_["cat"]
    all_members = [c for group in fb.groups for c in group]

    assert "rare" not in all_members and OTHER in all_members  # pooled
    woe = binner.transform(pd.DataFrame({"cat": ["never_seen"]}))["cat"].iloc[0]
    other_bin = next(i for i, g in enumerate(fb.groups) if OTHER in g)
    assert woe == pytest.approx(fb.woe[other_bin])  # unseen -> OTHER bin
    assert binner.bins_["cat"].table()["event_rate"].is_monotonic_increasing


def test_rejects_non_binary_target():
    with pytest.raises(ValueError):
        WoEBinner().fit(pd.DataFrame({"x": [1.0, 2.0, 3.0]}), [0, 1, 2])
