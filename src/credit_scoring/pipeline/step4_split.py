"""Step 4: split the labelled applicants into train / valid / test.

    train  fits the models
    valid  early stopping and model choice
    test   untouched until the final comparison: an unbiased estimate

Stratified on the default flag, so each part has the same default rate. The split is
saved once (applicant id -> part), so every later step uses the same applicants.
The dataset has no application dates, so an out-of-time split is not possible.

    python -m credit_scoring.pipeline.step4_split
"""

from __future__ import annotations

import logging

import polars as pl
from sklearn.model_selection import train_test_split

from credit_scoring.config import get_paths, load_config, setup_logging
from credit_scoring.tracking import stage

log = logging.getLogger(__name__)


def split(cfg: dict) -> None:
    paths = get_paths(cfg)
    id_col = cfg["data"]["id_col"]
    target = cfg["data"]["target"]
    seed = cfg["seed"]

    # 1. Labelled applicants, sorted: the same seed on the same order gives the same split
    labels = pl.read_parquet(paths.processed / "features_train.parquet", columns=[id_col, target])
    labels = labels.sort(id_col).to_pandas()

    # 2. Test first, then validation out of the rest
    test_size = cfg["data"]["test_size"]
    valid_share_of_rest = cfg["data"]["valid_size"] / (1 - test_size)
    rest, test = train_test_split(labels, test_size=test_size, stratify=labels[target], random_state=seed)
    train, valid = train_test_split(
        rest, test_size=valid_share_of_rest, stratify=rest[target], random_state=seed
    )

    # 3. Save: applicant id -> part
    parts = {"train": train, "valid": valid, "test": test}
    splits = pl.concat(
        pl.DataFrame({id_col: part[id_col].to_numpy(), "split": name}) for name, part in parts.items()
    )
    splits.write_parquet(paths.processed / "splits.parquet")
    for name, part in parts.items():
        log.info(
            "%-5s %7s applicants, default rate %.2f%%", name, f"{len(part):,}", 100 * part[target].mean()
        )


def main() -> None:
    setup_logging()
    with stage("split"):
        split(load_config())


if __name__ == "__main__":
    main()
