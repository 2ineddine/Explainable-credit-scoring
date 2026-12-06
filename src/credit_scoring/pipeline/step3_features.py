"""Step 3: build one row of features per applicant (data/interim -> data/processed).

1. Aggregate each history table to one row per applicant (credit_scoring.features).
2. For the train and the test applications alike:
   a) application features,
   b) left-join every history aggregate (no history -> nulls, the applicant stays),
   c) ratios that combine several tables,
   d) save features_<part>.parquet.

    python -m credit_scoring.pipeline.step3_features
"""

from __future__ import annotations

import logging
from functools import partial
from pathlib import Path

import polars as pl

from credit_scoring import features
from credit_scoring.config import get_paths, load_config, setup_logging
from credit_scoring.features.common import ID, TARGET, collect_in_slices
from credit_scoring.tracking import progress, stage

log = logging.getLogger(__name__)

N_STEPS = 7  # 5 history tables, then the train and the test applications


def build_features(cfg: dict) -> None:
    paths = get_paths(cfg)
    recent_days = cfg["features"]["recent_window_days"]
    n_slices = cfg["features"]["n_partitions"]

    # 1. History tables -> one row per applicant
    history = aggregate_history(paths.interim, recent_days, n_slices)

    # 2. Application + history -> feature table, for train and test
    for step, part in enumerate(["train", "test"], start=len(history) + 1):
        table = applicant_features(read_table(paths.interim, f"application_{part}"), history)
        table.write_parquet(paths.processed / f"features_{part}.parquet")
        finished(step, f"features_{part}", table)


def aggregate_history(folder: Path, recent_days: int, n_slices: int) -> list[pl.DataFrame]:
    """Each history table aggregated to one row per applicant.

    The bureau tables fit in memory at once. The four Home Credit tables (up to 13.6
    million rows) are aggregated in slices of applicants: same result, less memory.
    """
    bureau = features.bureau_features(
        read_table(folder, "bureau"), read_table(folder, "bureau_balance"), recent_days
    )
    previous = partial(features.previous_application_features, recent_days=recent_days)
    installments = partial(features.installments_features, recent_days=recent_days)

    table = bureau.collect(engine="streaming")
    history = [finished(1, "bureau", table)]

    table = collect_in_slices(previous, read_table(folder, "previous_application"), n_slices)
    history.append(finished(2, "previous_application", table))

    table = collect_in_slices(installments, read_table(folder, "installments_payments"), n_slices)
    history.append(finished(3, "installments", table))

    table = collect_in_slices(features.pos_cash_features, read_table(folder, "pos_cash_balance"), n_slices)
    history.append(finished(4, "pos_cash", table))

    table = collect_in_slices(
        features.credit_card_features, read_table(folder, "credit_card_balance"), n_slices
    )
    history.append(finished(5, "credit_card", table))
    return history


def applicant_features(application: pl.LazyFrame, history: list[pl.DataFrame]) -> pl.DataFrame:
    """Application features + every history aggregate + cross-table ratios."""
    df = features.application_features(application)
    for table in history:
        df = df.join(table.lazy(), on=ID, how="left")
    df = features.cross_table_features(df)

    # Float32 halves the memory. Counts become floats too, so that "no history" (null)
    # survives the conversion to pandas instead of turning into 0.
    numeric = [
        col for col, dtype in df.collect_schema().items() if dtype.is_numeric() and col not in (ID, TARGET)
    ]
    df = df.with_columns(pl.col(numeric).cast(pl.Float32))
    return df.sort(ID).collect()  # sorted: joins do not keep the row order


def read_table(folder: Path, name: str) -> pl.LazyFrame:
    return pl.scan_parquet(folder / f"{name}.parquet")


def finished(step: int, name: str, table: pl.DataFrame) -> pl.DataFrame:
    """Log a finished table and move the dashboard's progress bar."""
    log.info("%-21s %9s rows x %3d columns", name, f"{table.height:,}", table.width)
    progress("features", step, N_STEPS, "tables")
    return table


def main() -> None:
    setup_logging()
    with stage("features"):
        build_features(load_config())


if __name__ == "__main__":
    main()
