"""The three boosting models behind one interface, on a small synthetic problem."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from credit_scoring.models.boosting import BOOSTERS

FAST = {
    "lightgbm": {"learning_rate": 0.1, "num_leaves": 7},
    "xgboost": {"learning_rate": 0.1, "max_depth": 3},
    "catboost": {"learning_rate": 0.1, "depth": 3},
}


def make_data(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    region = rng.choice(["north", "south", "east"], size=n)
    logit = -2 + 1.5 * x + np.where(region == "south", 1.0, 0.0)
    X = pd.DataFrame({"x": x, "noise": rng.normal(size=n), "region": region})
    X.loc[rng.random(n) < 0.1, "x"] = np.nan  # missing values are handled natively
    return X, (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)


@pytest.mark.parametrize("name", list(BOOSTERS))
def test_booster_learns_and_reports(name):
    X, y = make_data(4000, seed=0)
    Xv, yv = make_data(2000, seed=1)
    reports = []
    model = BOOSTERS[name](FAST[name], early_stopping_rounds=20, seed=0)
    model.fit(X, y, Xv, yv, on_iteration=lambda i, auc, loss: reports.append((i, auc, loss)))

    pd_ = model.predict_proba(Xv)
    assert pd_.shape == (len(Xv),) and ((pd_ > 0) & (pd_ < 1)).all()
    assert roc_auc_score(yv, pd_) > 0.7
    assert reports and 0.5 < reports[-1][1] <= 1  # progress was reported with a validation AUC
    assert 1 <= model.best_iteration_ <= reports[-1][0]

    imp = model.importance()
    assert imp.sum() == pytest.approx(1) and imp.index[0] == "x"  # the real signal comes first

    # a category never seen in training does not break scoring
    unseen = Xv.head(5).assign(region="west")
    assert np.isfinite(model.predict_proba(unseen)).all()
