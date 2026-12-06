"""Features from the repayments of earlier Home Credit loans: late and partial payments."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import ID, YEAR, safe_div


def installments_features(inst: pl.LazyFrame, recent_days: int) -> pl.LazyFrame:
    """One row per applicant: how often, how late and how fully they paid."""
    # 1. One row per installment: a payment made in two parts is not an underpayment
    per_installment = inst.group_by(
        [ID, "SK_ID_PREV", "NUM_INSTALMENT_VERSION", "NUM_INSTALMENT_NUMBER"]
    ).agg(
        AMT_DUE=pl.col("AMT_INSTALMENT").max(),
        DAY_DUE=pl.col("DAYS_INSTALMENT").min(),
        AMT_PAID=pl.col("AMT_PAYMENT").sum(),
        DAY_PAID=pl.col("DAYS_ENTRY_PAYMENT").max(),
    )

    # 2. One row per applicant
    days_late = (pl.col("DAY_PAID") - pl.col("DAY_DUE")).clip(lower_bound=0)
    days_early = (pl.col("DAY_DUE") - pl.col("DAY_PAID")).clip(lower_bound=0)
    late = days_late > 0
    recent = pl.col("DAY_DUE") >= -recent_days
    shortfall = (pl.col("AMT_DUE") - pl.col("AMT_PAID")).clip(lower_bound=0)

    return (
        per_installment.group_by(ID)
        .agg(
            INST_COUNT=pl.len(),
            INST_COUNT_12M=recent.sum(),
            INST_LATE_COUNT=late.sum(),
            INST_LATE_COUNT_12M=(late & recent).sum(),
            INST_LATE_30_COUNT=(days_late > 30).sum(),
            INST_DAYS_LATE_MAX=days_late.max(),
            INST_DAYS_LATE_MAX_12M=days_late.filter(recent).max(),  # [Kaggle] recent weighs most
            INST_DAYS_LATE_MEAN=days_late.mean(),
            INST_DAYS_LATE_MEAN_12M=days_late.filter(recent).mean(),
            INST_DAYS_EARLY_MEAN=days_early.mean(),
            INST_LAST_DAYS_LATE=days_late.sort_by("DAY_DUE").last(),  # the most recent instalment
            INST_YEARS_SINCE_LAST_LATE=-pl.col("DAY_DUE").filter(late).max() / YEAR,
            INST_UNDERPAID_COUNT=(pl.col("AMT_PAID") < pl.col("AMT_DUE") - 1).sum(),  # 1 unit of slack
            INST_UNPAID_AMOUNT=shortfall.sum(),
            PAID=pl.col("AMT_PAID").sum(),
            DUE=pl.col("AMT_DUE").sum(),
            PAID_12M=pl.col("AMT_PAID").filter(recent).sum(),
            DUE_12M=pl.col("AMT_DUE").filter(recent).sum(),
        )
        .with_columns(
            INST_LATE_RATIO=safe_div(pl.col("INST_LATE_COUNT"), pl.col("INST_COUNT")),
            INST_LATE_RATIO_12M=safe_div(pl.col("INST_LATE_COUNT_12M"), pl.col("INST_COUNT_12M")),
            INST_PAID_TO_DUE=safe_div(pl.col("PAID"), pl.col("DUE")),
            INST_PAID_TO_DUE_12M=safe_div(pl.col("PAID_12M"), pl.col("DUE_12M")),
        )
        .drop("PAID", "DUE", "PAID_12M", "DUE_12M")
    )
