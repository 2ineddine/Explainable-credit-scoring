"""Features from the application form itself: who applies, for what loan."""

from __future__ import annotations

import polars as pl

from credit_scoring.features.common import NO_DATE, no_date_to_null, safe_div, years_before

EXTERNAL_SCORES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]  # credit scores, 0-1
# Credit-bureau enquiries in windows that do not overlap: hour, day, week, month, quarter, year
ENQUIRIES = [f"AMT_REQ_CREDIT_BUREAU_{w}" for w in ["HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR"]]
DATE_COLUMNS = [
    "DAYS_BIRTH",
    "DAYS_EMPLOYED",
    "DAYS_REGISTRATION",
    "DAYS_ID_PUBLISH",
    "DAYS_LAST_PHONE_CHANGE",
]


def application_features(app: pl.LazyFrame) -> pl.LazyFrame:
    """Clean the application and add affordability ratios and score summaries."""
    columns = app.collect_schema()
    documents = [c for c in columns.names() if c.startswith("FLAG_DOCUMENT_")]
    # The building statistics come as _AVG, _MODE and _MEDI near-duplicates: keep _AVG
    duplicates = [
        c
        for c in columns.names()
        if c.endswith(("_MODE", "_MEDI")) and columns[c].is_numeric() and c != "TOTALAREA_MODE"
    ]
    income = pl.col("AMT_INCOME_TOTAL")
    credit = pl.col("AMT_CREDIT")
    annuity = pl.col("AMT_ANNUITY")

    return (
        # 1. Cleaning: codes that mean "unknown"
        app.with_columns(
            DAYS_EMPLOYED_ANOMALY=(pl.col("DAYS_EMPLOYED") == NO_DATE).cast(pl.Int8),  # pensioners
            DAYS_EMPLOYED=no_date_to_null("DAYS_EMPLOYED"),
            CODE_GENDER=pl.when(pl.col("CODE_GENDER") != "XNA").then(pl.col("CODE_GENDER")),
        )
        # 2. New features
        .with_columns(
            # Dates in years, easier to read on a scorecard
            AGE_YEARS=years_before("DAYS_BIRTH"),
            YEARS_EMPLOYED=years_before("DAYS_EMPLOYED"),
            YEARS_REGISTRATION=years_before("DAYS_REGISTRATION"),
            YEARS_ID_PUBLISH=years_before("DAYS_ID_PUBLISH"),
            YEARS_LAST_PHONE_CHANGE=years_before("DAYS_LAST_PHONE_CHANGE"),
            # Affordability of the requested loan
            CREDIT_TO_INCOME=safe_div(credit, income),
            ANNUITY_TO_INCOME=safe_div(annuity, income),
            ANNUITY_TO_CREDIT=safe_div(annuity, credit),  # about 1 / loan term
            CREDIT_TO_GOODS=safe_div(credit, pl.col("AMT_GOODS_PRICE")),  # loan-to-value
            INCOME_PER_FAMILY_MEMBER=safe_div(income, pl.col("CNT_FAM_MEMBERS")),
            # External scores [Kaggle: their combinations are the strongest single signals]
            EXT_SOURCE_MEAN=pl.mean_horizontal(EXTERNAL_SCORES),
            EXT_SOURCE_MIN=pl.min_horizontal(EXTERNAL_SCORES),
            EXT_SOURCE_MAX=pl.max_horizontal(EXTERNAL_SCORES),
            EXT_SOURCE_STD=pl.concat_list(EXTERNAL_SCORES).list.std(),
            EXT_SOURCE_PRODUCT=pl.col("EXT_SOURCE_1") * pl.col("EXT_SOURCE_2") * pl.col("EXT_SOURCE_3"),
            EXT_SOURCE_N_MISSING=pl.sum_horizontal([pl.col(c).is_null() for c in EXTERNAL_SCORES]),
            DOCUMENT_COUNT=pl.sum_horizontal(documents),
            # Lenders who looked the applicant up in the past year (null if not reported)
            CREDIT_ENQUIRIES_12M=sum(pl.col(c) for c in ENQUIRIES),
            # Share of the applicant's social circle that defaulted in the last 30 days
            SOCIAL_CIRCLE_DEFAULT_RATE=safe_div(
                pl.col("DEF_30_CNT_SOCIAL_CIRCLE"), pl.col("OBS_30_CNT_SOCIAL_CIRCLE")
            ),
        )
        .with_columns(EMPLOYED_TO_AGE=safe_div(pl.col("YEARS_EMPLOYED"), pl.col("AGE_YEARS")))
        # 3. Drop what was replaced
        .drop(*DATE_COLUMNS, *documents, *duplicates)
    )
