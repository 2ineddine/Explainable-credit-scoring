"""A neural network (multi-layer perceptron): a different family of model from the trees.

    model = NeuralNet(params, seed=42)
    model.fit(X, y, X_valid, y_valid, on_iteration=report)   # report(epoch, auc, logloss)
    pd_ = model.predict_proba(X)                               # probability of default
    model.importance()                                         # share of importance per feature

Why a network: trees cut the inputs into boxes, a network learns smooth combinations
of them. The two make different mistakes, so their mean PD ranks applicants better than
either alone: the top Kaggle solutions on this data blended networks with the boosting models.

Networks need prepared inputs (trees do not):
- Rank-gauss: each number is replaced by its rank, spread on a normal distribution.
  Skewed amounts (incomes, credit sums) and outliers become well-behaved inputs.
  It is the input trick of Michael Jahrer's winning Kaggle networks.
- Missing values: set to 0 (the median after rank-gauss), plus a flag. Values go missing
  in blocks (no credit bureau history: every BUREAU_* feature), so one flag per block.
- Categories: one-hot, the rare ones pooled.

Training follows the boosting models: no class weights, early stopping on the validation
log loss (checked after every epoch), and the network of the best epoch is kept.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer

MAX_EPOCHS = 200  # an upper bound: early stopping decides
RARE_CATEGORY = 0.005  # categories held by fewer applicants are pooled (as in the scorecard)
IMPORTANCE_SAMPLE = 10_000  # validation applicants used to measure the importance


# ============================================================================
# 1. Input preparation
# ============================================================================
class InputPreparation:
    """Applicants -> network inputs: rank-gauss numbers, missing-value flags, one-hot categories."""

    def __init__(self, seed: int = 42):
        self.seed = seed

    def fit(self, X: pd.DataFrame) -> InputPreparation:
        """Learn the ranks, the missing-value blocks and the categories of the training applicants."""
        self.categorical_ = [col for col in X.columns if not pd.api.types.is_numeric_dtype(X[col])]
        self.numeric_ = [col for col in X.columns if col not in self.categorical_]

        self.rank_gauss_ = QuantileTransformer(output_distribution="normal", random_state=self.seed)
        self.rank_gauss_.fit(X[self.numeric_])
        self.missing_flags_ = missing_blocks(X[self.numeric_])
        self.one_hot_ = OneHotEncoder(
            min_frequency=RARE_CATEGORY,
            handle_unknown="infrequent_if_exist",  # a new category joins the rare ones
            sparse_output=False,
            dtype=np.float32,
        )
        self.one_hot_.fit(as_text(X[self.categorical_]))
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """One row of float32 inputs per applicant."""
        numbers = self.rank_gauss_.transform(X[self.numeric_])
        np.nan_to_num(numbers, copy=False, nan=0.0)  # missing -> 0, the median after rank-gauss
        flags = X[self.missing_flags_].isna().to_numpy(np.float32)
        categories = self.one_hot_.transform(as_text(X[self.categorical_]))
        return np.hstack([numbers, flags, categories], dtype=np.float32)


def missing_blocks(X: pd.DataFrame) -> list[str]:
    """One feature per block of features that are always missing together.

    An applicant with no bureau history misses every BUREAU_* feature: one flag says it all.
    """
    return list(missing_block_members(X))


def missing_block_members(X: pd.DataFrame) -> dict[str, list[str]]:
    """First feature of each block of features missing together -> every feature of the block."""
    blocks: dict[bytes, list[str]] = {}  # pattern of missing rows -> features with that pattern
    for col in X.columns:
        missing = X[col].isna().to_numpy()
        if missing.any():
            blocks.setdefault(np.packbits(missing).tobytes(), []).append(col)
    return {features[0]: features for features in blocks.values()}


def as_text(X: pd.DataFrame) -> pd.DataFrame:
    """Categories as plain text, a missing one as the category 'missing'."""
    return X.astype("object").fillna("missing")


# ============================================================================
# 2. The network
# ============================================================================
class NeuralNet:
    """Multi-layer perceptron (scikit-learn), same interface as the boosting models."""

    def __init__(self, params: dict, seed: int = 42):
        self.patience = params["patience"]  # epochs without progress before stopping
        self.params = {key: value for key, value in params.items() if key != "patience"}
        self.seed = seed

    def fit(self, X: pd.DataFrame, y, X_valid: pd.DataFrame, y_valid, on_iteration=None) -> NeuralNet:
        """Train on (X, y), early-stopped on (X_valid, y_valid).

        on_iteration(epoch, valid_auc, valid_logloss) is called after every epoch.
        """
        self.features_ = list(X.columns)

        # 1. Inputs prepared with what the training applicants show (nothing from validation)
        self.inputs_ = InputPreparation(self.seed).fit(X)

        # 2. Training, one epoch at a time
        self.model_, self.best_iteration_ = self._train(
            self.inputs_.transform(X),
            np.asarray(y),
            self.inputs_.transform(X_valid),
            np.asarray(y_valid),
            on_iteration or _ignore,
        )

        # 3. Importance: the validation AUC lost when a feature is shuffled
        self.importance_ = shuffle_importance(self, X_valid, np.asarray(y_valid), self.seed)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Probability of default."""
        return self.model_.predict_proba(self.inputs_.transform(X))[:, 1]

    def importance(self) -> pd.Series:
        """Share of the total importance of each feature, strongest first."""
        importance = self.importance_.clip(lower=0)  # below 0: shuffling helped, by chance
        return (importance / importance.sum()).sort_values(ascending=False)

    def _train(self, X, y, X_valid, y_valid, report) -> tuple[MLPClassifier, int]:
        """The network of the epoch with the lowest validation log loss, and that epoch."""
        network = MLPClassifier(random_state=self.seed, **self.params)
        best, best_loss, best_epoch = None, np.inf, 0

        for epoch in range(1, MAX_EPOCHS + 1):
            network.partial_fit(X, y, classes=[0, 1])  # one pass over the training applicants
            pd_valid = network.predict_proba(X_valid)[:, 1]
            loss = log_loss(y_valid, pd_valid)
            report(epoch, roc_auc_score(y_valid, pd_valid), loss)

            if loss < best_loss:
                best, best_loss, best_epoch = copy.deepcopy(network), loss, epoch
            elif epoch - best_epoch >= self.patience:
                break
        return best, best_epoch


# ============================================================================
# 3. Importance (shared with TabM)
# ============================================================================
def shuffle_importance(model, X_valid: pd.DataFrame, y_valid: np.ndarray, seed: int) -> pd.Series:
    """Validation AUC lost when a feature is shuffled, on a sample of the validation applicants."""
    rows = np.random.default_rng(seed).permutation(len(X_valid))[:IMPORTANCE_SAMPLE]
    result = permutation_importance(
        model, X_valid.iloc[rows], y_valid[rows], scoring=_auc, n_repeats=1, random_state=seed
    )
    return pd.Series(result.importances_mean, index=model.features_)


def _auc(model, X: pd.DataFrame, y: np.ndarray) -> float:
    return roc_auc_score(y, model.predict_proba(X))


def _ignore(*args) -> None:
    """Default progress callback: do nothing."""
