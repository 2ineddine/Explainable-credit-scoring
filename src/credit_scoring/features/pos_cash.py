"""Features from the monthly status of earlier Home Credit POS and cash loans."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import ID, current, latest, safe_div


def pos_cash_features(pos: pl.LazyFrame) -> pl.LazyFrame:
    """One row per applicant: months late and instalments still to pay."""
    # 1. Months -> one row per loan
    late = pl.col("SK_DPD") > 0  # DPD = days past due
    per_loan = pos.group_by([ID, "SK_ID_PREV"]).agg(
        MONTHS=pl.len(),
        LATE=late.sum(),
        LATE_12M=(late & (pl.col("MONTHS_BALANCE") >= -12)).sum(),
        DPD_MAX=pl.col("SK_DPD").max(),
        DPD_DEF_MAX=pl.col("SK_DPD_DEF").max(),
        COMPLETED=(pl.col("NAME_CONTRACT_STATUS") == "Completed").any(),
        REMAINING=latest("CNT_INSTALMENT_FUTURE"),
        LAST_MONTH=pl.col("MONTHS_BALANCE").max(),
        DPD_LATEST=latest("SK_DPD"),
    )

    # 2. Loans -> one row per applicant
    return (
        per_loan.group_by(ID)
        .agg(
            POS_LOAN_COUNT=pl.len(),
            POS_COMPLETED_COUNT=pl.col("COMPLETED").sum(),
            POS_MONTHS=pl.col("MONTHS").sum(),
            POS_LATE_MONTHS=pl.col("LATE").sum(),
            POS_LATE_MONTHS_12M=pl.col("LATE_12M").sum(),
            POS_DPD_MAX=pl.col("DPD_MAX").max(),
            POS_DPD_DEF_MAX=pl.col("DPD_DEF_MAX").max(),
            POS_REMAINING_INSTALMENTS=pl.col("REMAINING").sum(),
            POS_DPD_NOW=current("DPD_LATEST"),  # late today on a running loan
        )
        .with_columns(POS_LATE_RATIO=safe_div(pl.col("POS_LATE_MONTHS"), pl.col("POS_MONTHS")))
    )
