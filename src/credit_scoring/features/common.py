"""Constants and Polars helpers shared by the feature modules."""

from __future__ import annotations

from collections.abc import Callable

import polars as pl

ID = "SK_ID_CURR"  # applicant id: the key of every feature table
TARGET = "TARGET"  # 1 = the applicant defaulted
YEAR = 365.25  # days
NO_DATE = 365243  # Home Credit's code for "no date" in the DAYS_* columns
CURRENT_MONTH = -3  # monthly tables: a loan reported from this month on is still current


def safe_div(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """numerator / denominator, null when the denominator is 0 or missing (never inf)."""
    return pl.when(denominator.is_not_null() & (denominator != 0)).then(numerator / denominator)


def years_before(col: str) -> pl.Expr:
    """A DAYS_* column (negative = before the application) as years before the application."""
    return -pl.col(col) / YEAR


def no_date_to_null(col: str) -> pl.Expr:
    """Replace the "no date" code by null, keeping the column name."""
    return pl.when(pl.col(col) != NO_DATE).then(pl.col(col)).alias(col)


def latest(col: str) -> pl.Expr:
    """Value in the most recent month of a monthly table."""
    return pl.col(col).sort_by("MONTHS_BALANCE").last()


def current(per_loan_value: str) -> pl.Expr:
    """Worst value over the loans still current (reported in the last months), else null."""
    return pl.col(per_loan_value).filter(pl.col("LAST_MONTH") >= CURRENT_MONTH).max()


def if_history(value: pl.Expr, history_length: pl.Expr) -> pl.Expr:
    """Keep "no history" (null) apart from "zero events": Polars sums an empty group to 0."""
    return pl.when(history_length > 0).then(value)


def collect_in_slices(
    feature_fn: Callable[[pl.LazyFrame], pl.LazyFrame], table: pl.LazyFrame, n_slices: int
) -> pl.DataFrame:
    """Run feature_fn on one slice of applicants at a time (SK_ID_CURR % n_slices).

    Every applicant falls in exactly one slice, so the result is the same as one big
    run, for a fraction of the memory: the largest table has 13.6 million rows.
    """
    slices = [
        feature_fn(table.filter(pl.col(ID) % n_slices == k)).collect(engine="streaming")
        for k in range(n_slices)
    ]
    return pl.concat(slices)
