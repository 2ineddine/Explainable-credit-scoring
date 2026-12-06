"""Model-ready data: the feature table cut into the train / valid / test splits.

    X, y = load_splits(cfg)
    X["train"], y["train"], X["valid"], ...

Shared by the training step and the later steps (explanations, fairness), so that
every step sees exactly the same applicants and the same model inputs.
"""

from __future__ import annotations

import logging

import polars as pl

from credit_scoring.config import get_paths

log = logging.getLogger(__name__)

SPLITS = ("train", "valid", "test")


def load_splits(cfg: dict, sample: int | None = None) -> tuple[dict, dict]:
    """X (model inputs) and y (default flag) of each split, indexed by applicant id.

    sample: keep about this many applicants in total (stratified), for quick runs.
    """
    paths = get_paths(cfg)
    id_col = cfg["data"]["id_col"]
    target = cfg["data"]["target"]

    # 1. Features + split label. Sorted by applicant: joins do not keep row order,
    #    and the boosting models sample rows, so the same order gives the same model.
    df = (
        pl.read_parquet(paths.processed / "features_train.parquet")
        .join(pl.read_parquet(paths.processed / "splits.parquet"), on=id_col)
        .sort(id_col)
        .to_pandas()
        .set_index(id_col)
    )

    # 2. Optional sample, stratified so each split keeps its default rate
    if sample:
        share = min(1.0, sample / len(df))
        by_split_and_target = df.groupby(["split", target], group_keys=False)
        df = by_split_and_target.sample(frac=share, random_state=cfg["seed"])

    # 3. One (X, y) pair per split
    inputs = model_inputs(df.columns, cfg)
    X = {split: df.loc[df["split"] == split, inputs] for split in SPLITS}
    y = {split: df.loc[df["split"] == split, target] for split in SPLITS}

    sizes = " | ".join(f"{split} {len(y[split]):,}" for split in SPLITS)
    log.info("%s applicants | %d model inputs", sizes, len(inputs))
    return X, y


def model_inputs(columns, cfg: dict) -> list[str]:
    """The columns a model may use: all but the target, the split label and the
    excluded ones (gender and application time: see configs/config.yaml)."""
    not_inputs = {cfg["data"]["target"], "split", *cfg["exclude"]}
    return [c for c in columns if c not in not_inputs]
