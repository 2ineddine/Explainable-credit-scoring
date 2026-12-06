"""Feature engineering: one module per Kaggle table, each giving one row per applicant.

    application ─┬─ bureau (loans at other lenders) ── bureau_balance (monthly status)
                 └─ previous_application (Home Credit) ─┬─ installments_payments
                                                         ├─ POS_CASH_balance
                                                         └─ credit_card_balance

Conventions
- History is dated relative to the application: DAYS_* = -30 means 30 days before applying.
- Names are spelled out (INST_LATE_COUNT_12M, not f_17) because they become reason codes.
- "No history" stays null, never 0: having no loans is not the same as repaying them on time.
- Ideas marked [Kaggle] come from the top solutions of the competition.

The functions are pure (LazyFrame in, LazyFrame out). Reading and writing files is the
job of credit_scoring.pipeline.step3_features.
"""

from credit_scoring.features.application import application_features
from credit_scoring.features.bureau import bureau_features
from credit_scoring.features.credit_card import credit_card_features
from credit_scoring.features.cross_table import cross_table_features
from credit_scoring.features.installments import installments_features
from credit_scoring.features.pos_cash import pos_cash_features
from credit_scoring.features.previous_application import previous_application_features

__all__ = [
    "application_features",
    "bureau_features",
    "previous_application_features",
    "installments_features",
    "pos_cash_features",
    "credit_card_features",
    "cross_table_features",
]
