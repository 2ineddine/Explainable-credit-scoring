"""Features from the monthly status of the applicant's Home Credit credit cards."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import ID, current, latest, safe_div


def credit_card_features(cc: pl.LazyFrame) -> pl.LazyFrame:
    """One row per applicant: utilisation, missed minimum payments, cash withdrawals."""
    # 1. Months -> one row per card
    utilisation = safe_div(pl.col("AMT_BALANCE"), pl.col("AMT_CREDIT_LIMIT_ACTUAL"))
    min_due = pl.col("AMT_INST_MIN_REGULARITY")
    paid = pl.col("AMT_PAYMENT_CURRENT").fill_null(0)
    per_card = cc.group_by([ID, "SK_ID_PREV"]).agg(
        MONTHS=pl.len(),
        UTIL_MEAN=utilisation.mean(),
        UTIL_MAX=utilisation.max(),
        UTIL_12M=utilisation.filter(pl.col("MONTHS_BALANCE") >= -12).mean(),
        BALANCE=latest("AMT_BALANCE"),
        LIMIT=latest("AMT_CREDIT_LIMIT_ACTUAL"),
        LATE=(pl.col("SK_DPD") > 0).sum(),
        DPD_MAX=pl.col("SK_DPD").max(),
        BELOW_MIN=((min_due > 0) & (paid < min_due)).sum(),
        DRAWN=pl.col("AMT_DRAWINGS_CURRENT").sum(),
        ATM=pl.col("AMT_DRAWINGS_ATM_CURRENT").sum(),
        LAST_MONTH=pl.col("MONTHS_BALANCE").max(),
        DPD_LATEST=latest("SK_DPD"),
    )

    # 2. Cards -> one row per applicant
    return per_card.group_by(ID).agg(
        CC_COUNT=pl.len(),
        CC_MONTHS=pl.col("MONTHS").sum(),
        CC_UTILISATION_MEAN=pl.col("UTIL_MEAN").mean(),
        CC_UTILISATION_MAX=pl.col("UTIL_MAX").max(),
        CC_UTILISATION_12M=pl.col("UTIL_12M").mean(),
        CC_LATE_MONTHS=pl.col("LATE").sum(),
        CC_DPD_MAX=pl.col("DPD_MAX").max(),
        CC_DPD_NOW=current("DPD_LATEST"),
        CC_BELOW_MIN_PAYMENT_MONTHS=pl.col("BELOW_MIN").sum(),
        # Today's utilisation over all cards
        CC_UTILISATION_LATEST=safe_div(pl.col("BALANCE").sum(), pl.col("LIMIT").sum()),
        # Share of the spending taken as cash: a sign of financial stress
        CC_CASH_ADVANCE_SHARE=safe_div(pl.col("ATM").sum(), pl.col("DRAWN").sum()),
    )
