"""Features from the credit bureau: the applicant's loans at other lenders.

bureau          one row per loan at another lender
bureau_balance  one row per loan and month: its repayment status
"""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import ID, YEAR, if_history, safe_div

# bureau_balance STATUS: 1 = 1-30 days past due, 2 = 31-60, ... 5 = 120+ or written off
LATE_STATUSES = ["1", "2", "3", "4", "5"]


def bureau_features(bureau: pl.LazyFrame, bureau_balance: pl.LazyFrame, recent_days: int) -> pl.LazyFrame:
    """One row per applicant: how much they owe elsewhere and how they repay it."""
    active = pl.col("CREDIT_ACTIVE") == "Active"
    closed = pl.col("CREDIT_ACTIVE") == "Closed"
    credit_type = pl.col("CREDIT_TYPE")
    card = credit_type == "Credit card"  # for cards: AMT_CREDIT_SUM = limit
    debt = pl.col("AMT_CREDIT_SUM_DEBT").clip(lower_bound=0)

    # 1. Monthly history -> one row per loan, then loans -> one row per applicant
    per_applicant = (
        bureau.join(monthly_status_per_loan(bureau_balance), on="SK_ID_BUREAU", how="left")
        .group_by(ID)
        .agg(
            # Number and age of the loans
            BUREAU_LOAN_COUNT=pl.len(),
            BUREAU_ACTIVE_COUNT=active.sum(),
            BUREAU_ACTIVE_CARD_COUNT=(active & card).sum(),
            BUREAU_MICROLOAN_COUNT=(credit_type == "Microloan").sum(),  # small, short, costly loans
            BUREAU_SECURED_COUNT=credit_type.is_in(["Car loan", "Mortgage"]).sum(),  # backed by an asset
            BUREAU_NEW_LOANS_12M=(pl.col("DAYS_CREDIT") >= -recent_days).sum(),  # credit hunger
            BUREAU_YEARS_SINCE_FIRST_LOAN=-pl.col("DAYS_CREDIT").min() / YEAR,
            BUREAU_YEARS_SINCE_LAST_LOAN=-pl.col("DAYS_CREDIT").max() / YEAR,
            BUREAU_YEARS_TO_LAST_END=pl.col("DAYS_CREDIT_ENDDATE").filter(active).max() / YEAR,
            BUREAU_CLOSED_EARLY_SHARE=(
                (pl.col("DAYS_ENDDATE_FACT") < pl.col("DAYS_CREDIT_ENDDATE")).filter(closed).mean()
            ),
            # Amounts owed
            BUREAU_ACTIVE_DEBT=debt.filter(active).sum(),
            BUREAU_ACTIVE_CREDIT=pl.col("AMT_CREDIT_SUM").filter(active).sum(),
            BUREAU_CARD_BALANCE=debt.filter(active & card).sum(),
            BUREAU_CARD_LIMIT=pl.col("AMT_CREDIT_SUM").filter(active & card).sum(),
            # Payment problems: overdue today, prolonged, the largest overdue amount ever
            BUREAU_OVERDUE_AMOUNT=pl.col("AMT_CREDIT_SUM_OVERDUE").sum(),
            BUREAU_MAX_DAYS_OVERDUE=pl.col("CREDIT_DAY_OVERDUE").max(),
            BUREAU_MAX_OVERDUE_EVER=pl.col("AMT_CREDIT_MAX_OVERDUE").max(),  # largest amount ever overdue
            BUREAU_OVERDUE_LOAN_COUNT=(pl.col("CREDIT_DAY_OVERDUE") > 0).sum(),
            BUREAU_PROLONGATIONS=pl.col("CNT_CREDIT_PROLONG").sum(),
            # Payment problems in the monthly history
            BUREAU_BALANCE_MONTHS=pl.col("BB_MONTHS").sum(),
            BUREAU_LATE_MONTHS=pl.col("BB_LATE").sum(),
            BUREAU_SEVERE_LATE_MONTHS=pl.col("BB_LATE_30").sum(),
            BUREAU_LATE_MONTHS_12M=pl.col("BB_LATE_12M").sum(),
            BUREAU_WORST_STATUS=pl.col("BB_WORST").max(),
        )
    )

    # 2. Ratios
    per_applicant = per_applicant.with_columns(
        BUREAU_ACTIVE_DEBT_RATIO=safe_div(pl.col("BUREAU_ACTIVE_DEBT"), pl.col("BUREAU_ACTIVE_CREDIT")),
        BUREAU_CARD_UTILISATION=safe_div(pl.col("BUREAU_CARD_BALANCE"), pl.col("BUREAU_CARD_LIMIT")),
    )

    # 3. Late-payment counts stay null for applicants without any monthly history
    months_of_history = pl.col("BUREAU_BALANCE_MONTHS")
    late_counts = [
        "BUREAU_LATE_MONTHS",
        "BUREAU_SEVERE_LATE_MONTHS",
        "BUREAU_LATE_MONTHS_12M",
        "BUREAU_WORST_STATUS",
    ]
    return per_applicant.with_columns(
        [if_history(pl.col(c), months_of_history).alias(c) for c in late_counts]
    )


def monthly_status_per_loan(bureau_balance: pl.LazyFrame) -> pl.LazyFrame:
    """One row per bureau loan: months reported, months late, worst status."""
    status = pl.col("STATUS")
    late = status.is_in(LATE_STATUSES)
    return bureau_balance.group_by("SK_ID_BUREAU").agg(
        BB_MONTHS=pl.len(),
        BB_LATE=late.sum(),
        BB_LATE_30=status.is_in(LATE_STATUSES[1:]).sum(),  # more than 30 days late
        BB_LATE_12M=(late & (pl.col("MONTHS_BALANCE") >= -12)).sum(),
        BB_WORST=pl.when(late).then(status.cast(pl.Int8, strict=False)).otherwise(0).max(),
    )
