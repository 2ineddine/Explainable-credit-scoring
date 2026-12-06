"""Features from the applicant's earlier applications at Home Credit."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import ID, YEAR, no_date_to_null, safe_div

MONTH = YEAR / 12  # days
DATE_COLUMNS = [
    "DAYS_FIRST_DRAWING",
    "DAYS_FIRST_DUE",
    "DAYS_LAST_DUE_1ST_VERSION",
    "DAYS_LAST_DUE",
    "DAYS_TERMINATION",
]
SCORE_REFUSALS = ["SCO", "SCOFR"]  # CODE_REJECT_REASON: refused by Home Credit's own score


def previous_application_features(prev: pl.LazyFrame, recent_days: int) -> pl.LazyFrame:
    """One row per applicant: refusals, running loans, and the price Home Credit charged."""
    status = pl.col("NAME_CONTRACT_STATUS")
    approved = status == "Approved"
    refused = status == "Refused"
    running = approved & (pl.col("DAYS_LAST_DUE_1ST_VERSION") > 0)  # last payment still ahead
    months = pl.col("CNT_PAYMENT")
    interest = yearly_interest_rate(approved, months)
    planned_end = pl.col("DAYS_LAST_DUE_1ST_VERSION")

    return (
        prev.with_columns([no_date_to_null(c) for c in DATE_COLUMNS])
        .group_by(ID)
        .agg(
            # Decisions
            PREV_APP_COUNT=pl.len(),
            PREV_APP_COUNT_12M=(pl.col("DAYS_DECISION") >= -recent_days).sum(),
            PREV_APPROVED_COUNT=approved.sum(),
            PREV_REFUSED_COUNT=refused.sum(),
            PREV_REFUSED_COUNT_2Y=(refused & (pl.col("DAYS_DECISION") >= -2 * recent_days)).sum(),
            PREV_REFUSED_BY_SCORE_COUNT=(refused & pl.col("CODE_REJECT_REASON").is_in(SCORE_REFUSALS)).sum(),
            PREV_CANCELED_COUNT=status.is_in(["Canceled", "Unused offer"]).sum(),
            PREV_LAST_REFUSED=refused.sort_by("DAYS_DECISION").last().cast(pl.Int8),
            PREV_YEARS_SINCE_LAST_DECISION=-pl.col("DAYS_DECISION").max() / YEAR,
            # Loans still being repaid: what is left, and until when
            PREV_RUNNING_COUNT=running.sum(),
            PREV_RUNNING_ANNUITY=pl.col("AMT_ANNUITY").filter(running).sum(),
            PREV_RUNNING_LEFT_TO_REPAY=(pl.col("AMT_ANNUITY") * planned_end / MONTH).filter(running).sum(),
            PREV_YEARS_TO_LAST_DUE=planned_end.filter(running).max() / YEAR,
            # Finished loans: repaid ahead of plan (> 0) or behind it (< 0)
            PREV_YEARS_ENDED_EARLY_MEAN=((planned_end - pl.col("DAYS_LAST_DUE")) / YEAR).mean(),
            # Terms of the approved loans
            PREV_ASKED_TO_GRANTED_MEAN=(
                safe_div(pl.col("AMT_APPLICATION"), pl.col("AMT_CREDIT")).filter(approved).mean()
            ),
            PREV_CREDIT_MEAN=pl.col("AMT_CREDIT").filter(approved).mean(),
            PREV_TERM_MONTHS_MEAN=months.filter(approved).mean(),
            PREV_DOWN_PAYMENT_RATE_MEAN=pl.col("RATE_DOWN_PAYMENT").mean(),
            # The price Home Credit charged, i.e. how risky it judged the applicant
            PREV_INTEREST_RATE_MEAN=interest.mean(),
            PREV_INTEREST_RATE_MAX=interest.max(),
            PREV_LAST_INTEREST_RATE=interest.sort_by("DAYS_DECISION").drop_nulls().last(),
            PREV_HIGH_YIELD_SHARE=(pl.col("NAME_YIELD_GROUP") == "high").filter(approved).mean(),
        )
        .with_columns(PREV_REFUSED_RATIO=safe_div(pl.col("PREV_REFUSED_COUNT"), pl.col("PREV_APP_COUNT")))
    )


def yearly_interest_rate(approved: pl.Expr, months: pl.Expr) -> pl.Expr:
    """[Kaggle, 1st place] Simple yearly interest rate of an approved loan.

    The price Home Credit charged reveals how risky it judged the applicant.
    Total repaid = annuity x number of monthly payments.
    """
    total_cost = safe_div(pl.col("AMT_ANNUITY") * months, pl.col("AMT_CREDIT")) - 1
    return pl.when(approved & (months > 0)).then(total_cost / months * 12)
