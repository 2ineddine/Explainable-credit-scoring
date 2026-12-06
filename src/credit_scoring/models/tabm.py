"""TabM (Gorishniy et al., ICLR 2025): k multi-layer perceptrons trained as one network.

    model = TabMNet(params, seed=42)
    model.fit(X, y, X_valid, y_valid, on_iteration=report)   # report(epoch, auc, logloss)
    pd_ = model.predict_proba(X)                               # probability of default
    model.importance()                                         # share of importance per feature

Why TabM: in the largest benchmark of deep learning on tabular data to date, it is the
network that comes closest to gradient-boosted trees. The k members share their weight
matrices (BatchEnsemble), each with its own small scaling vectors, so an ensemble of k
networks costs little more than one, and their mean PD is better than any member's.

Same inputs as the scikit-learn network (rank-gauss numbers, missing-value flags, one-hot
categories), same rules as every challenger: no class weights, early stopping on the
validation log loss after every epoch, the weights of the best epoch kept.
Training follows the paper: AdamW, each member scored by its own log loss.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss, roc_auc_score
from tabm import TabM

from credit_scoring.models.neural_net import InputPreparation, shuffle_importance

MAX_EPOCHS = 100  # an upper bound: early stopping decides
PREDICT_BATCH = 8192  # applicants per forward pass when predicting


class TabMNet:
    """TabM (PyTorch, CPU), same interface as the boosting models."""

    def __init__(self, params: dict, seed: int = 42):
        self.params = params
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, X_valid: pd.DataFrame, y_valid, on_iteration=None) -> TabMNet:
        """Train on (X, y), early-stopped on (X_valid, y_valid).

        on_iteration(epoch, valid_auc, valid_logloss) is called after every epoch.
        """
        torch.manual_seed(self.seed)
        self.features_ = list(X.columns)

        # 1. Inputs prepared with what the training applicants show (nothing from validation)
        self.inputs_ = InputPreparation(self.seed).fit(X)
        inputs = torch.from_numpy(self.inputs_.transform(X))
        target = torch.as_tensor(np.asarray(y), dtype=torch.float32)
        inputs_valid = torch.from_numpy(self.inputs_.transform(X_valid))

        # 2. The network: k members of n_blocks layers of d_block units
        p = self.params
        self.model_ = TabM.make(
            n_num_features=inputs.shape[1],
            d_out=1,  # one logit: the log-odds of default
            k=p["k"],
            n_blocks=p["n_blocks"],
            d_block=p["d_block"],
            dropout=p["dropout"],
        )

        # 3. Training, one epoch at a time
        self.best_iteration_ = self._train(inputs, target, inputs_valid, np.asarray(y_valid), on_iteration)

        # 4. Importance: the validation AUC lost when a feature is shuffled
        self.importance_ = shuffle_importance(self, X_valid, np.asarray(y_valid), self.seed)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default: the mean of the k members' probabilities."""
        return self._predict(torch.from_numpy(self.inputs_.transform(X)))

    def importance(self) -> pd.Series:
        """Share of the total importance of each feature, strongest first."""
        importance = self.importance_.clip(lower=0)  # below 0: shuffling helped, by chance
        return (importance / importance.sum()).sort_values(ascending=False)

    def _train(self, inputs, target, inputs_valid, y_valid, report) -> int:
        """Keep the weights of the epoch with the lowest validation log loss; return that epoch."""
        p = self.params
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        shuffle = torch.Generator().manual_seed(self.seed)
        best_state, best_loss, best_epoch = None, np.inf, 0

        for epoch in range(1, MAX_EPOCHS + 1):
            self.model_.train()
            for batch in torch.randperm(len(target), generator=shuffle).split(p["batch_size"]):
                logits = self.model_(inputs[batch]).squeeze(-1)  # (applicants, k members)
                members_target = target[batch, None].expand_as(logits)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, members_target)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            pd_valid = self._predict(inputs_valid)
            valid_loss = log_loss(y_valid, pd_valid)
            if report:
                report(epoch, roc_auc_score(y_valid, pd_valid), valid_loss)
            if valid_loss < best_loss:
                best_state, best_loss, best_epoch = copy.deepcopy(self.model_.state_dict()), valid_loss, epoch
            elif epoch - best_epoch >= p["patience"]:
                break

        self.model_.load_state_dict(best_state)
        return best_epoch

    @torch.no_grad()
    def _predict(self, inputs: torch.Tensor) -> np.ndarray:
        self.model_.eval()  # no dropout
        pds = [
            torch.sigmoid(self.model_(batch).squeeze(-1)).mean(dim=1)  # mean over the k members
            for batch in inputs.split(PREDICT_BATCH)
        ]
        return torch.cat(pds).double().numpy()
