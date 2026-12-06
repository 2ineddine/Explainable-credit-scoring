"""Ratios that combine the application with the history tables (computed after the joins)."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import safe_div


def cross_table_features(df: pl.LazyFrame) -> pl.LazyFrame:
    """Total debt and repayment burden against income, recent lateness across all loans."""
    income = pl.col("AMT_INCOME_TOTAL")
    other_debt = pl.col("BUREAU_ACTIVE_DEBT").fill_null(0)  # no bureau loan = no debt
    other_annuities = pl.col("PREV_RUNNING_ANNUITY").fill_null(0)
    return df.with_columns(
        DEBT_TO_INCOME=safe_div(pl.col("AMT_CREDIT") + other_debt, income),
        BUREAU_DEBT_TO_INCOME=safe_div(pl.col("BUREAU_ACTIVE_DEBT"), income),
        TOTAL_ANNUITY_TO_INCOME=safe_div(pl.col("AMT_ANNUITY") + other_annuities, income),
        # [Kaggle] Is this loan unusually big for this applicant?
        CREDIT_TO_PREV_CREDIT=safe_div(pl.col("AMT_CREDIT"), pl.col("PREV_CREDIT_MEAN")),
        TOTAL_LATE_COUNT_12M=pl.sum_horizontal(
            "INST_LATE_COUNT_12M", "POS_LATE_MONTHS_12M", "BUREAU_LATE_MONTHS_12M"
        ),
    )
