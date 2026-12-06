"""TabM and the Explainable Boosting Machine, on the small synthetic problem of the network test."""

import pytest
from sklearn.metrics import roc_auc_score

from credit_scoring.models.ebm import EBM
from credit_scoring.models.tabm import TabMNet
from synthetic import make_data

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
EBM_FAST = {"interactions": 2, "outer_bags": 2, "max_rounds": 500, "n_jobs": 1}


def test_tabm_learns_reports_and_keeps_its_best_epoch():
    X, y = make_data(4000, seed=0)
    Xv, yv = make_data(2000, seed=1)
    reports = []
    model = TabMNet(TABM_FAST, seed=0)
    model.fit(X, y, Xv, yv, on_iteration=lambda i, auc, loss: reports.append((i, auc, loss)))

    pd_ = model.predict_proba(Xv)
    assert pd_.shape == (len(Xv),) and ((pd_ > 0) & (pd_ < 1)).all()
    assert roc_auc_score(yv, pd_) > 0.7
    assert [r[0] for r in reports] == list(range(1, len(reports) + 1))  # one report per epoch
    best_loss = min(r[2] for r in reports)
    assert reports[model.best_iteration_ - 1][2] == best_loss  # the best epoch is the one kept
    imp = model.importance()
    assert imp.sum() == pytest.approx(1) and imp.index[0] == "x"


def test_ebm_learns_and_names_its_terms():
    X, y = make_data(4000, seed=0)
    Xv, yv = make_data(2000, seed=1)
    model = EBM(EBM_FAST, seed=0).fit(X, y, Xv, yv)

    pd_ = model.predict_proba(Xv)
    assert pd_.shape == (len(Xv),) and ((pd_ > 0) & (pd_ < 1)).all()
    assert roc_auc_score(yv, pd_) > 0.7
    assert model.best_iteration_ is None
    imp = model.importance()
    assert imp.sum() == pytest.approx(1) and imp.index[0] == "x"
    assert any(" & " in term for term in imp.index)  # pairwise terms
