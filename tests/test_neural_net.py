"""The neural network and its input preparation, on a small synthetic problem."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_scoring.models.neural_net import InputPreparation, NeuralNet, missing_blocks

FAST = {
    "hidden_layer_sizes": [16],
    "batch_size": 256,
    "learning_rate_init": 0.01,
    "alpha": 1e-4,
    "patience": 3,
}


def make_data(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.lognormal(size=n)  # skewed, like an income: rank-gauss straightens it
    region = rng.choice(["north", "south", "east"], size=n)
    logit = -2 + 1.5 * np.log(x) + np.where(region == "south", 1.0, 0.0)
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "region": region})
    X.loc[rng.random(n) < 0.1, "x"] = np.nan
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


def test_network_learns_and_reports():
    X, y = make_data(4000, seed=0)
    Xv, yv = make_data(2000, seed=1)
    reports = []
    model = NeuralNet(FAST, seed=0)
    model.fit(X, y, Xv, yv, on_iteration=lambda i, auc, loss: reports.append((i, auc, loss)))

    pd_ = model.predict_proba(Xv)
    assert pd_.shape == (len(Xv),) and ((pd_ > 0) & (pd_ < 1)).all()
    assert roc_auc_score(yv, pd_) > 0.7
    assert [r[0] for r in reports] == list(range(1, len(reports) + 1))  # one report per epoch
    assert 1 <= model.best_iteration_ <= len(reports)

    imp = model.importance()
    assert imp.sum() == pytest.approx(1) and imp.index[0] == "x"  # the real signal comes first

    # a category never seen in training does not break scoring
    unseen = Xv.head(5).assign(region="west")
    assert np.isfinite(model.predict_proba(unseen)).all()


def test_one_missing_flag_per_block():
    X = pd.DataFrame(
        {
            "bureau_a": [1.0, np.nan, 3.0, np.nan],
            "bureau_b": [2.0, np.nan, 1.0, np.nan],  # missing with bureau_a: same block
            "card": [np.nan, 1.0, 2.0, 3.0],
            "age": [30.0, 40.0, 50.0, 60.0],  # never missing: no flag
        }
    )
    assert missing_blocks(X) == ["bureau_a", "card"]


def test_inputs_are_complete_numbers():
    X, _ = make_data(1000, seed=0)
    inputs = InputPreparation().fit(X).transform(X)

    # 2 numbers + 1 missing flag (x) + 3 regions
    assert inputs.shape == (1000, 6) and inputs.dtype == np.float32
    assert np.isfinite(inputs).all()
