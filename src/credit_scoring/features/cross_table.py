"""Ratios that combine the application with the history tables (computed after the joins)."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import safe_div


def cross_table_features(df: pl.LazyFrame) -> pl.LazyFrame:
    """Total debt and repayment burden against income, lateness across all loans."""
    income = pl.col("AMT_INCOME_TOTAL")
    other_debt = pl.col("BUREAU_ACTIVE_DEBT").fill_null(0)  # no bureau loan = no debt
    home_credit_debt = pl.col("PREV_RUNNING_LEFT_TO_REPAY").fill_null(0)
    other_annuities = pl.col("PREV_RUNNING_ANNUITY").fill_null(0)
    return df.with_columns(
        # This loan, debt at other lenders and what is left to repay at Home Credit
        DEBT_TO_INCOME=safe_div(pl.col("AMT_CREDIT") + other_debt + home_credit_debt, income),
        BUREAU_DEBT_TO_INCOME=safe_div(pl.col("BUREAU_ACTIVE_DEBT"), income),
        TOTAL_ANNUITY_TO_INCOME=safe_div(pl.col("AMT_ANNUITY") + other_annuities, income),
        # [Kaggle] Is this loan unusually big for this applicant?
        CREDIT_TO_PREV_CREDIT=safe_div(pl.col("AMT_CREDIT"), pl.col("PREV_CREDIT_MEAN")),
        TOTAL_LATE_COUNT_12M=pl.sum_horizontal(
            "INST_LATE_COUNT_12M", "POS_LATE_MONTHS_12M", "BUREAU_LATE_MONTHS_12M"
        ),
        # Late today on any loan, here or at another lender
        DAYS_PAST_DUE_NOW=pl.max_horizontal("BUREAU_MAX_DAYS_OVERDUE", "POS_DPD_NOW", "CC_DPD_NOW"),
    )
