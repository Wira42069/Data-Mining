"""Batch scoring used by the demo app: file reading, validation, scoring and the value estimate."""
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.scoring import (CampaignAssumptions, CustomerFileError, compare_call_strategies,
                         estimate_monthly_charge, expected_call_value, format_probability, read_customer_file,
                         score_customers, suggest_actions, validate_customers)
SAMPLE_CSV = Path(__file__).resolve().parents[1] / "app" / "sample_customers.csv"
N_SAMPLE = 25


def _csv_bytes(df: pd.DataFrame, sep=",") -> bytes:
    return df.to_csv(index=False, sep=sep).encode()


# --------------------------------------------------------------- reading ----
def test_reads_the_sample_file():
    df = read_customer_file("sample_customers.csv", SAMPLE_CSV.read_bytes())
    assert len(df) == N_SAMPLE and "customer_ref" in df.columns


def test_reads_semicolon_csv_and_excel(sample_customers):
    semi = read_customer_file("list.csv", _csv_bytes(sample_customers, sep=";"))
    assert list(semi.columns) == list(sample_customers.columns)
    buf = io.BytesIO()
    sample_customers.to_excel(buf, index=False)
    xlsx = read_customer_file("list.xlsx", buf.getvalue())
    assert len(xlsx) == N_SAMPLE


def test_reads_non_utf8_text():
    data = "customer_ref,Contract\nCAFÉ-1,Two year\n".encode("cp1252")
    assert read_customer_file("x.csv", data)["customer_ref"][0] == "CAFÉ-1"


@pytest.mark.parametrize("name, data, message", [
    ("x.csv", b"", "empty"),
    ("x.csv", b"a,b\n", "no customer rows"),
    ("x.txt", b"a,b\n1,2\n", ".csv or .xlsx"),
    ("x.xls", b"a,b\n1,2\n", ".csv or .xlsx"),
    ("x.xlsx", b"this is not an excel file", "could not be read"),
    ("x.csv", b"Contract,Contract\nTwo year,One year\n", "more than once"),
])
def test_bad_files_give_friendly_errors(name, data, message):
    with pytest.raises(CustomerFileError, match=message):
        read_customer_file(name, data)


def test_row_limit():
    with pytest.raises(CustomerFileError, match="at most"):
        read_customer_file("x.csv", b"a\n" + b"1\n" * 11, max_rows=10)


# ---------------------------------------------------------- monthly bill ----
def test_monthly_bill_from_the_price_list(sample_customers):
    a = {"Phone Service": "Yes", "Multiple Lines": "No", "Internet Service": "Fiber optic",
         "Online Security": "No", "Online Backup": "No", "Device Protection": "No", "Tech Support": "No",
         "Streaming TV": "Yes", "Streaming Movies": "No"}
    assert estimate_monthly_charge(a) == pytest.approx(80.0)        # 20 + 50 + 10
    est = estimate_monthly_charge(sample_customers)
    assert np.abs(est - sample_customers["Monthly Charges"]).max() < 2  # sample file is tariff-consistent


# ------------------------------------------------------------ validation ----
def _as_text(df):
    return df.astype(str)


def test_sample_file_validates_cleanly(model, sample_customers):
    check = validate_customers(_as_text(sample_customers), model.feature_options)
    assert check.ok and not check.warnings, check.warnings
    assert check.data["Tenure Months"].dtype.kind in "if"


def test_case_and_spacing_differences_are_accepted(model, sample_customers):
    df = _as_text(sample_customers).rename(columns={"Tenure Months": "tenure_months"})
    df["Contract"] = df["Contract"].str.upper() + "  "
    check = validate_customers(df, model.feature_options)
    assert check.ok
    assert set(check.data["Contract"]) <= set(model.feature_options["Contract"])


def test_two_columns_mapping_to_one_name_is_an_error(model, sample_customers):
    df = _as_text(sample_customers)
    df["tenure_months"] = df["Tenure Months"]
    check = validate_customers(df, model.feature_options)
    assert not check.ok and "more than once" in check.errors[0]


def test_missing_column_is_an_error(model, sample_customers):
    check = validate_customers(_as_text(sample_customers.drop(columns=["Contract"])), model.feature_options)
    assert not check.ok and "Contract" in check.errors[0] and check.data is None


def test_optional_columns_may_be_missing(model, sample_customers):
    df = _as_text(sample_customers.drop(columns=["Monthly Charges", "Gender", "Senior Citizen"]))
    check = validate_customers(df, model.feature_options)
    assert check.ok
    assert any("estimated from the services" in w for w in check.warnings)
    np.testing.assert_allclose(check.data["Monthly Charges"], estimate_monthly_charge(check.data))


def test_unknown_category_and_bad_numbers_name_the_rows(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[2, "Contract"] = "Weekly"
    df.loc[4, "Total Charges"] = "abc"
    df.loc[5, "Tenure Months"] = "inf"
    check = validate_customers(df, model.feature_options)
    assert not check.ok
    joined = " ".join(check.errors)
    assert "Weekly" in joined and "row 4" in joined     # data row 2 = spreadsheet row 4
    assert "Total Charges" in joined and "row 6" in joined
    assert "Tenure Months" in joined and "row 7" in joined


def test_blank_total_is_estimated_with_a_warning(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[0, "Total Charges"] = ""
    check = validate_customers(df, model.feature_options)
    assert check.ok
    row = check.data.iloc[0]
    assert row["Total Charges"] == pytest.approx(row["Tenure Months"] * row["Monthly Charges"])
    assert any("estimated" in w for w in check.warnings)


def test_out_of_range_and_inconsistent_rows_are_warnings(model, sample_customers):
    df = _as_text(sample_customers)
    df.loc[1, "Tenure Months"] = "120"
    df.loc[0, "Internet Service"] = "No"       # but add-ons still say Yes/No
    check = validate_customers(df, model.feature_options)
    assert check.ok
    assert any("training range" in w for w in check.warnings)
    assert any("Internet Service" in w for w in check.warnings)


# --------------------------------------------------------------- scoring ----
def test_score_customers_orders_and_keeps_reference(model, sample_customers):
    check = validate_customers(_as_text(sample_customers), model.feature_options)
    scored = score_customers(model, check.data)
    assert list(scored.columns[:3]) == ["customer_ref", "churn_probability", "risk_label"]
    assert scored["churn_probability"].is_monotonic_decreasing
    assert set(scored["risk_label"]) <= {"High", "Medium", "Low"}
    assert len(scored) == N_SAMPLE and "Monthly Charges" in scored.columns


CUSTOMER = {"Contract": "Month-to-month", "Tenure Months": 3, "Internet Service": "Fiber optic",
            "Tech Support": "No", "Online Security": "Yes", "Payment Method": "Electronic check",
            "Monthly Charges": 80.0}


def test_suggest_actions_only_uses_risk_raising_groups():
    raising = pd.DataFrame({"feature": ["Contract", "Payment method"], "contribution": [1.0, 0.5]})
    ideas = suggest_actions(CUSTOMER, raising, "High")
    assert any("contract" in i for i in ideas) and any("automatic payment" in i for i in ideas)
    lowering = pd.DataFrame({"feature": ["Contract"], "contribution": [-1.0]})
    assert "No specific action" in suggest_actions(CUSTOMER, lowering, "High")[0]


def test_low_risk_customers_get_no_call():
    raising = pd.DataFrame({"feature": ["Contract"], "contribution": [1.0]})
    ideas = suggest_actions(CUSTOMER, raising, "Low")
    assert len(ideas) == 1 and "no call" in ideas[0]
    assert suggest_actions(CUSTOMER, raising, "Medium")[0].startswith("Medium risk")


def test_cheaper_plan_only_for_bills_above_the_limit():
    services = pd.DataFrame({"feature": ["Services"], "contribution": [1.0]})
    cheap = {**CUSTOMER, "Internet Service": "DSL", "Monthly Charges": 25.0}
    assert not any("cheaper plan" in i for i in suggest_actions(cheap, services, "High"))
    assert any("cheaper plan" in i for i in suggest_actions(CUSTOMER, services, "High"))


@pytest.mark.parametrize("p, text", [(0.003, "<1%"), (0.0099, "<1%"), (0.01, "1%"), (0.613, "61%"),
                                     (0.99, "99%"), (0.996, ">99%")])
def test_format_probability(p, text):
    assert format_probability(p) == text


# ------------------------------------------------------------ value maths ----
A = CampaignAssumptions(call_cost=10, offer_cost=50, gross_margin=0.5, save_rate=0.4, months_kept=12,
                        non_churn_accept_rate=0.5)


def test_expected_call_value_hand_computed():
    # Saved churner: 0.5 x 0.4 x (0.5 x 12 x 80 - 50) = 0.2 x 430 = 86
    # Loyal customer takes the offer: 0.5 x 0.5 x 50 = 12.5; call: 10.  86 - 12.5 - 10 = 63.5
    assert expected_call_value(0.5, 80, A) == pytest.approx(63.5)
    # Nobody churns: the call and the wasted offers are pure cost.
    assert expected_call_value(0.0, 80, A) == pytest.approx(-0.5 * 50 - 10)


@pytest.mark.parametrize("kwargs", [{"save_rate": 1.2}, {"gross_margin": -0.1}, {"call_cost": -1},
                                    {"months_kept": float("nan")}, {"non_churn_accept_rate": 2}])
def test_assumptions_are_validated(kwargs):
    with pytest.raises(ValueError):
        CampaignAssumptions(**kwargs)


def test_expected_call_value_rejects_bad_inputs():
    with pytest.raises(ValueError):
        expected_call_value(1.5, 80, A)
    with pytest.raises(ValueError):
        expected_call_value(0.5, -1, A)


def test_compare_call_strategies():
    scored = pd.DataFrame({
        "churn_probability": [0.8, 0.4, 0.1],
        "risk_label": ["High", "Medium", "Low"],
        "Monthly Charges": [100.0, 50.0, 20.0],
    })
    plans = compare_call_strategies(scored, A).set_index("plan")
    high = plans.loc["High risk only (call list)"]
    assert high["customers_called"] == 1
    assert high["expected_customers_saved"] == pytest.approx(0.32)
    assert high["net_value"] == pytest.approx(expected_call_value(0.8, 100, A))
    assert high["net_value"] == pytest.approx(high["margin_kept"] - high["campaign_cost"])
    everyone = plans.loc["Everyone on the list"]
    assert everyone["expected_churners_reached"] == pytest.approx(1.3)
    # Customer 3 (10%, $20/month) loses money: 0.04 x (120 - 50) - 0.45 - ... < 0
    assert plans.loc["Only where the expected value is positive", "customers_called"] == 2
    # The positive-value plan is never worse than any other plan.
    assert plans["net_value"].max() == pytest.approx(plans.loc["Only where the expected value is positive",
                                                                "net_value"])
