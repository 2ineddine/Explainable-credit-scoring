"""Feature engineering on tiny hand-made tables whose answers are known."""

import polars as pl
import pytest

from credit_scoring import features as ft
from credit_scoring.features.common import collect_in_slices, safe_div


def test_safe_div_returns_null_on_zero():
    df = pl.DataFrame({"a": [1.0, 1.0, 1.0], "b": [2.0, 0.0, None]})
    out = df.select(r=safe_div(pl.col("a"), pl.col("b")))["r"].to_list()
    assert out == [0.5, None, None]


def test_application_cleaning_and_ratios():
    app = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 2],
            "CODE_GENDER": ["F", "XNA"],
            "DAYS_BIRTH": [-36525, -18262],
            "DAYS_EMPLOYED": [-3652, 365243],  # 2nd applicant: "not employed" code
            "DAYS_REGISTRATION": [-100.0, -200.0],
            "DAYS_ID_PUBLISH": [-100, -200],
            "DAYS_LAST_PHONE_CHANGE": [-10.0, -20.0],
            "AMT_INCOME_TOTAL": [100_000.0, 50_000.0],
            "AMT_CREDIT": [300_000.0, 100_000.0],
            "AMT_ANNUITY": [20_000.0, 10_000.0],
            "AMT_GOODS_PRICE": [250_000.0, None],
            "CNT_FAM_MEMBERS": [2.0, 1.0],
            "EXT_SOURCE_1": [0.2, None],
            "EXT_SOURCE_2": [0.4, 0.5],
            "EXT_SOURCE_3": [0.6, None],
            "FLAG_DOCUMENT_2": [1, 0],
            "FLAG_DOCUMENT_3": [1, 1],
            "APARTMENTS_AVG": [0.1, 0.2],
            "APARTMENTS_MODE": [0.1, 0.2],
            "TOTALAREA_MODE": [0.1, 0.2],
            "OBS_30_CNT_SOCIAL_CIRCLE": [4.0, 0.0],
            "DEF_30_CNT_SOCIAL_CIRCLE": [1.0, 0.0],
            **{
                f"AMT_REQ_CREDIT_BUREAU_{w}": [1.0, None]
                for w in ["HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR"]
            },
        }
    )
    out = ft.application_features(app).collect()

    assert out["AGE_YEARS"].to_list() == pytest.approx([100.0, 50.0], abs=0.01)
    assert out["DAYS_EMPLOYED_ANOMALY"].to_list() == [0, 1]
    assert out["YEARS_EMPLOYED"][1] is None
    assert out["CODE_GENDER"][1] is None
    assert out["CREDIT_TO_INCOME"].to_list() == [3.0, 2.0]
    assert out["ANNUITY_TO_INCOME"].to_list() == [0.2, 0.2]
    assert out["CREDIT_TO_GOODS"][1] is None
    assert out["EXT_SOURCE_MEAN"].to_list() == pytest.approx([0.4, 0.5])
    assert out["EXT_SOURCE_N_MISSING"].to_list() == [0, 2]
    assert out["EXT_SOURCE_STD"][0] == pytest.approx(0.2)  # sample std of 0.2, 0.4, 0.6
    assert out["EXT_SOURCE_PRODUCT"][0] == pytest.approx(0.048)
    assert out["DOCUMENT_COUNT"].to_list() == [2, 1]
    assert out["CREDIT_ENQUIRIES_12M"].to_list() == [6.0, None]  # not reported: unknown, not 0
    assert out["SOCIAL_CIRCLE_DEFAULT_RATE"].to_list() == [0.25, None]
    # replaced or redundant columns are gone, unique ones kept
    assert "DAYS_BIRTH" not in out.columns and "FLAG_DOCUMENT_3" not in out.columns
    assert "APARTMENTS_MODE" not in out.columns and "TOTALAREA_MODE" in out.columns


def test_installments_partial_payments_and_lateness():
    inst = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1],
            "SK_ID_PREV": [10, 10, 10, 10],
            "NUM_INSTALMENT_VERSION": [1, 1, 1, 1],
            "NUM_INSTALMENT_NUMBER": [1, 1, 2, 3],
            "DAYS_INSTALMENT": [-100.0, -100.0, -70.0, -40.0],
            # instalment 1 paid in two halves on time; 2 paid 10 days late; 3 underpaid
            "DAYS_ENTRY_PAYMENT": [-105.0, -101.0, -60.0, -40.0],
            "AMT_INSTALMENT": [1000.0, 1000.0, 1000.0, 1000.0],
            "AMT_PAYMENT": [500.0, 500.0, 1000.0, 400.0],
        }
    )
    out = ft.installments_features(inst, recent_days=365).collect().row(0, named=True)

    assert out["INST_COUNT"] == 3  # partial payments collapsed
    assert out["INST_LATE_COUNT"] == 1
    assert out["INST_DAYS_LATE_MAX"] == 10
    assert out["INST_UNDERPAID_COUNT"] == 1  # the two halves are not underpayments
    assert out["INST_PAID_TO_DUE"] == pytest.approx(2400 / 3000)
    assert out["INST_UNPAID_AMOUNT"] == pytest.approx(600)
    assert out["INST_LAST_DAYS_LATE"] == 0  # the latest instalment was on time
    assert out["INST_YEARS_SINCE_LAST_LATE"] == pytest.approx(70 / 365.25)


def test_previous_applications_interest_rate_and_last_refusal():
    prev = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "NAME_CONTRACT_STATUS": ["Approved", "Approved", "Refused"],
            "CODE_REJECT_REASON": ["XAP", "XAP", "SCOFR"],
            "NAME_YIELD_GROUP": ["high", "low_normal", "XNA"],
            "DAYS_DECISION": [-900, -500, -100],  # the latest application was refused
            # 12 x 1100 repaid for 12000 over a year: 10% a year; 24 x 600 for 12000 over 2 years: 10% a year
            "AMT_ANNUITY": [1100.0, 600.0, 900.0],
            "CNT_PAYMENT": [12.0, 24.0, 12.0],
            "AMT_CREDIT": [12000.0, 12000.0, 0.0],
            "AMT_APPLICATION": [12000.0, 12000.0, 10000.0],
            "RATE_DOWN_PAYMENT": [0.0, 0.0, None],
            "DAYS_FIRST_DRAWING": [365243.0, 365243.0, None],
            "DAYS_FIRST_DUE": [-870.0, -470.0, None],
            "DAYS_LAST_DUE_1ST_VERSION": [-540.0, 250.0, None],  # 2nd loan still running
            "DAYS_LAST_DUE": [365243.0, 365243.0, None],
            "DAYS_TERMINATION": [365243.0, 365243.0, None],
        }
    )
    out = ft.previous_application_features(prev, recent_days=365).collect().row(0, named=True)

    assert out["PREV_INTEREST_RATE_MEAN"] == pytest.approx(0.1)
    assert out["PREV_INTEREST_RATE_MAX"] == pytest.approx(0.1)  # refused application ignored
    assert out["PREV_LAST_REFUSED"] == 1
    assert out["PREV_REFUSED_RATIO"] == pytest.approx(1 / 3)
    assert out["PREV_RUNNING_COUNT"] == 1
    assert out["PREV_RUNNING_LEFT_TO_REPAY"] == pytest.approx(600 * 250 / (365.25 / 12))
    assert out["PREV_LAST_INTEREST_RATE"] == pytest.approx(0.1)  # last approved, not last refused
    assert out["PREV_REFUSED_BY_SCORE_COUNT"] == 1
    assert out["PREV_HIGH_YIELD_SHARE"] == pytest.approx(0.5)


def test_bureau_without_monthly_history_is_unknown_not_clean():
    bureau = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 2],
            "SK_ID_BUREAU": [100, 200],
            "CREDIT_ACTIVE": ["Active", "Closed"],
            "CREDIT_TYPE": ["Credit card", "Consumer credit"],
            "DAYS_CREDIT": [-200, -1000],
            "AMT_CREDIT_SUM": [1000.0, 5000.0],
            "AMT_CREDIT_SUM_DEBT": [400.0, 0.0],
            "AMT_CREDIT_SUM_OVERDUE": [0.0, 0.0],
            "CREDIT_DAY_OVERDUE": [0, 0],
            "CNT_CREDIT_PROLONG": [0, 0],
            "DAYS_CREDIT_ENDDATE": [730.5, -400.0],
            "DAYS_ENDDATE_FACT": [None, -500.0],  # applicant 2 closed 100 days early
            "AMT_CREDIT_MAX_OVERDUE": [None, 50.0],
        }
    )
    bureau_balance = pl.LazyFrame(
        {"SK_ID_BUREAU": [100, 100, 100], "MONTHS_BALANCE": [-3, -2, -1], "STATUS": ["0", "1", "C"]}
    )
    out = ft.bureau_features(bureau, bureau_balance, recent_days=365).collect().sort("SK_ID_CURR")

    assert out["BUREAU_CARD_UTILISATION"][0] == pytest.approx(0.4)
    assert out["BUREAU_LATE_MONTHS"].to_list() == [1, None]  # applicant 2 has no monthly history
    assert out["BUREAU_WORST_STATUS"][0] == 1
    assert out["BUREAU_YEARS_TO_LAST_END"].to_list() == pytest.approx([2.0, None], nan_ok=True)
    assert out["BUREAU_CLOSED_EARLY_SHARE"].to_list() == [None, 1.0]
    assert out["BUREAU_MAX_OVERDUE_EVER"].to_list() == [None, 50.0]


def test_days_past_due_now_ignores_loans_no_longer_reported():
    pos = pl.LazyFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 1],
            "SK_ID_PREV": [10, 10, 20, 20],
            # loan 10 ended two years ago, 15 days late; loan 20 is current, 3 days late
            "MONTHS_BALANCE": [-25, -24, -2, -1],
            "SK_DPD": [0, 15, 0, 3],
            "SK_DPD_DEF": [0, 0, 0, 0],
            "NAME_CONTRACT_STATUS": ["Active", "Completed", "Active", "Active"],
            "CNT_INSTALMENT_FUTURE": [1.0, 0.0, 6.0, 5.0],
        }
    )
    out = ft.pos_cash_features(pos).collect().row(0, named=True)
    assert out["POS_DPD_MAX"] == 15
    assert out["POS_DPD_NOW"] == 3


def test_slicing_gives_the_same_result_as_one_run():
    rng_ids = list(range(1, 101))
    pos = pl.LazyFrame(
        {
            "SK_ID_CURR": rng_ids * 3,
            "SK_ID_PREV": [i * 10 for i in rng_ids] * 3,
            "MONTHS_BALANCE": [-3] * 100 + [-2] * 100 + [-1] * 100,
            "SK_DPD": [i % 3 for i in range(300)],
            "SK_DPD_DEF": [0] * 300,
            "NAME_CONTRACT_STATUS": ["Active"] * 300,
            "CNT_INSTALMENT_FUTURE": [5.0] * 300,
        }
    )
    whole = ft.pos_cash_features(pos).collect().sort("SK_ID_CURR")
    sliced = collect_in_slices(ft.pos_cash_features, pos, n_slices=4).sort("SK_ID_CURR")
    assert whole.equals(sliced)
