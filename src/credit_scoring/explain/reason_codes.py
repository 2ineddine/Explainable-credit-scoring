"""Reason codes: the principal reasons for a decision, read off the SHAP values.

    reasons = by_reason(shap.values)        # applicants x reasons, in log-odds
    codes = top_reasons(reasons)            # the four reasons that raise each PD the most

A reason is a family of features that measure one fact about the applicant ("Late or missed
payments"), not a single feature. The models spread the credit for one fact over every feature
that measures it (EXT_SOURCE_1, _2, _3 and their mean), and the applicant is told the fact.
A reason's contribution is the sum of its features' SHAP values, so reasons still add up to
the log-odds.

Only a reason that pushes the PD above the average applicant's can explain a refusal. Up to four
are given, strongest first, as in US adverse-action notices (Regulation B) and credit-bureau
reason codes.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

N_REASONS = 4  # reasons given per decision

# Reason -> its features (regular expressions, each matched against the whole name).
# Every feature must belong to exactly one reason: the explain step checks it.
REASONS = {
    "External credit scores": [r"EXT_SOURCE_.*"],
    "Late or missed payments": [
        r"INST_(LATE|DAYS_LATE|LAST_DAYS_LATE|YEARS_SINCE_LAST_LATE|UNDERPAID|UNPAID|PAID_TO_DUE|DAYS_EARLY).*",
        r"POS_(LATE|DPD).*",
        r"CC_(LATE|DPD|BELOW_MIN).*",
        r"BUREAU_(OVERDUE|MAX_DAYS_OVERDUE|MAX_OVERDUE|LATE|SEVERE_LATE|WORST_STATUS|PROLONGATIONS).*",
        r"TOTAL_LATE_COUNT_12M",
        r"DAYS_PAST_DUE_NOW",
    ],
    "Debt and income": [
        r"AMT_INCOME_TOTAL|AMT_ANNUITY|INCOME_PER_FAMILY_MEMBER",
        r"(CREDIT|ANNUITY|DEBT|BUREAU_DEBT|TOTAL_ANNUITY)_TO_INCOME",
        r"BUREAU_ACTIVE_(COUNT|DEBT|CREDIT|DEBT_RATIO)",
        r"PREV_RUNNING_.*",
        r"PREV_YEARS_TO_LAST_DUE|BUREAU_YEARS_TO_LAST_END|POS_REMAINING_INSTALMENTS",
    ],
    "Credit card use": [r"CC_(UTILISATION|CASH_ADVANCE|COUNT|MONTHS).*", r"BUREAU_(CARD|ACTIVE_CARD)_.*"],
    "Loan applied for": [
        r"NAME_CONTRACT_TYPE|AMT_CREDIT|AMT_GOODS_PRICE|ANNUITY_TO_CREDIT|CREDIT_TO_(GOODS|PREV_CREDIT)"
    ],
    "Recent demand for credit": [
        r"AMT_REQ_CREDIT_BUREAU_.*",
        r"CREDIT_ENQUIRIES_12M|BUREAU_NEW_LOANS_12M|PREV_APP_COUNT_12M",
        r"BUREAU_YEARS_SINCE_LAST_LOAN|PREV_YEARS_SINCE_LAST_DECISION",
    ],
    "Past refusals": [r"PREV_(REFUSED|LAST_REFUSED|CANCELED|ASKED_TO_GRANTED).*"],
    "Price of past loans": [
        r"PREV_(INTEREST_RATE|LAST_INTEREST_RATE|HIGH_YIELD|DOWN_PAYMENT|CREDIT|TERM_MONTHS).*"
    ],
    "Credit history": [
        r"BUREAU_(LOAN_COUNT|YEARS_SINCE_FIRST_LOAN|BALANCE_MONTHS|CLOSED_EARLY_SHARE|MICROLOAN_COUNT|SECURED_COUNT)",
        r"PREV_(APP_COUNT|APPROVED_COUNT|YEARS_ENDED_EARLY_MEAN)",
        r"INST_COUNT.*",
        r"POS_(LOAN_COUNT|COMPLETED_COUNT|MONTHS)",
    ],
    "Employment": [
        r"YEARS_EMPLOYED|DAYS_EMPLOYED_ANOMALY|EMPLOYED_TO_AGE",
        r"OCCUPATION_TYPE|ORGANIZATION_TYPE|NAME_INCOME_TYPE|FLAG_(EMP|WORK)_PHONE",
        r"(REG|LIVE)_(REGION|CITY)_NOT_WORK_(REGION|CITY)",
    ],
    "Age": [r"AGE_YEARS"],
    "Family situation": [r"NAME_FAMILY_STATUS|CNT_CHILDREN|CNT_FAM_MEMBERS"],
    "Education": [r"NAME_EDUCATION_TYPE"],
    "Home, car and region": [
        r"NAME_HOUSING_TYPE|FLAG_OWN_(REALTY|CAR)|OWN_CAR_AGE|YEARS_REGISTRATION",
        r"REGION_(POPULATION_RELATIVE|RATING_CLIENT.*)",
        r"REG_(REGION|CITY)_NOT_LIVE_(REGION|CITY)",
        r".*_(AVG|MODE)",  # the applicant's building: size, age, materials
    ],
    "Social circle": [r".*SOCIAL_CIRCLE.*"],  # defaults among the people the applicant named
    "Application details": [
        r"FLAG_(MOBIL|CONT_MOBILE|PHONE|EMAIL)|NAME_TYPE_SUITE|DOCUMENT_COUNT",
        r"YEARS_(ID_PUBLISH|LAST_PHONE_CHANGE)",
    ],
}

# Grounds of discrimination under the US Equal Credit Opportunity Act (age and marital status),
# age also under EU law (Charter of Fundamental Rights, art. 21): to be watched in the reasons
SENSITIVE = ("Age", "Family situation")


def reason_of(features) -> dict[str, str]:
    """The reason each feature belongs to; an error if a feature has none, or more than one."""
    found = {}
    for feature in features:
        matches = [
            reason
            for reason, patterns in REASONS.items()
            if any(re.fullmatch(pattern, feature) for pattern in patterns)
        ]
        if len(matches) != 1:
            raise ValueError(f"{feature} must belong to exactly one reason, not {matches or 'none'}")
        found[feature] = matches[0]
    return found


def by_reason(values: pd.DataFrame) -> pd.DataFrame:
    """SHAP values summed over the features of each reason: applicants x reasons.

    Every reason is a column, 0 for a reason none of the model's features measures.
    """
    reasons = pd.Series(reason_of(values.columns))
    summed = values.T.groupby(reasons).sum().T
    return summed.reindex(columns=list(REASONS), fill_value=0.0)


def top_reasons(reasons: pd.DataFrame, n: int = N_REASONS) -> pd.DataFrame:
    """The n reasons that raise each applicant's PD the most, strongest first.

    Columns reason_1..n (name) and contribution_1..n (log-odds); empty where fewer reasons
    push the PD up.
    """
    values = reasons.to_numpy()
    order = np.argsort(-values, axis=1, kind="stable")[:, :n]
    strongest = np.take_along_axis(values, order, axis=1)
    raises_pd = strongest > 0
    names = np.where(raises_pd, np.asarray(reasons.columns, dtype=object)[order], None)
    table = {}
    for i in range(n):
        table[f"reason_{i + 1}"] = names[:, i]
        table[f"contribution_{i + 1}"] = np.where(raises_pd[:, i], strongest[:, i], np.nan)
    return pd.DataFrame(table, index=reasons.index)
