"""
Putting the model to use (KDD stage 5): everything the demo app does with a customer
list, kept out of the Streamlit file so it can be unit-tested (tests/test_scoring.py).

read_customer_file()      parse an uploaded CSV / Excel file, with clear error messages
validate_customers()      check columns, categories and numbers against the training data
score_customers()         calibrated churn probability and risk label, riskiest first
format_probability()      probability as text for the screen
suggest_actions()         retention ideas linked to the SHAP groups that raise the risk
compare_call_strategies() expected value of calling different parts of the list

The value calculation is only meaningful because the model's probabilities are
calibrated (stage 04): the sum of the probabilities of the called customers is the
expected number of real churners among them.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

from . import config

MAX_ROWS = 50_000
INTERNET_ADDONS = ["Online Security", "Online Backup", "Device Protection",
                   "Tech Support", "Streaming TV", "Streaming Movies"]


class CustomerFileError(ValueError):
    """The uploaded file cannot be read; the message is shown to the user as is."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def _decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise CustomerFileError("The file's text encoding could not be read. Save it as UTF-8 CSV and try again.")


def read_customer_file(name: str, data: bytes, max_rows: int = MAX_ROWS) -> pd.DataFrame:
    """
    Read an uploaded .csv or .xlsx file into a DataFrame of strings.

    Values are read as text so nothing is silently converted; validate_customers()
    does the checking. Comma- and semicolon-separated CSV files are both accepted
    (Excel saves CSV with semicolons in some regional settings).
    """
    if not data:
        raise CustomerFileError("The file is empty.")
    suffix = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    try:
        if suffix == "csv":
            df = pd.read_csv(io.StringIO(_decode(data)), sep=None, engine="python", dtype=str)
        elif suffix in ("xlsx", "xls"):
            df = pd.read_excel(io.BytesIO(data), dtype=str)
        else:
            raise CustomerFileError("Please upload a .csv or .xlsx file.")
    except CustomerFileError:
        raise
    except pd.errors.EmptyDataError:
        raise CustomerFileError("The file has no columns or rows.") from None
    except Exception as err:  # malformed CSV, corrupt or password-protected Excel file, ...
        raise CustomerFileError(f"The file could not be read ({type(err).__name__}). "
                                "Check that it is a valid CSV or Excel file.") from None
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all")
    if df.empty:
        raise CustomerFileError("The file has a header but no customer rows.")
    if len(df) > max_rows:
        raise CustomerFileError(f"The file has {len(df):,} rows; the demo accepts at most {max_rows:,}.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
@dataclass
class ValidationResult:
    data: pd.DataFrame | None                 # cleaned rows, ready to score (None if there are errors)
    errors: list[str] = field(default_factory=list)    # the file must be fixed
    warnings: list[str] = field(default_factory=list)  # scored anyway, but worth knowing

    @property
    def ok(self) -> bool:
        return not self.errors


def _key(text: str) -> str:
    return re.sub(r"[\s_]+", " ", str(text)).strip().lower()


def _rows(mask: pd.Series) -> str:
    """'rows 2, 5 and 9' using spreadsheet row numbers (header = row 1)."""
    rows = [str(i + 2) for i in np.flatnonzero(mask.to_numpy())]
    shown = rows[:5] + (["..."] if len(rows) > 5 else [])
    return f"row{'s' if len(rows) > 1 else ''} {', '.join(shown)}"


def validate_customers(df: pd.DataFrame, options: Mapping[str, object]) -> ValidationResult:
    """
    Check an uploaded list against the categories and ranges the model saw in training.

    `options` is ChurnRiskModel.feature_options: the allowed levels of every categorical
    attribute and min / max / median of every numeric one. Column names and category
    values are matched ignoring case and extra spaces ("tenure_months", "yes").
    """
    errors, warnings = [], []
    out = df.copy()

    # Column names: accept case / space / underscore differences.
    canonical = {_key(c): c for c in config.FEATURES}
    out = out.rename(columns={c: canonical[_key(c)] for c in out.columns
                              if _key(c) in canonical and c not in config.FEATURES})
    missing = [c for c in config.FEATURES if c not in out.columns]
    if missing:
        return ValidationResult(None, [f"Missing column(s): {', '.join(missing)}."])

    # Categorical attributes: values must be levels seen in training.
    for col in config.CATEGORICAL_FEATURES:
        allowed = {_key(v): v for v in options[col]}
        raw = out[col].fillna("").astype(str).str.strip()
        mapped = raw.map(lambda v: allowed.get(_key(v)))
        bad = mapped.isna()
        if bad.any():
            values = ", ".join(sorted(set(raw[bad]))[:5]) or "(blank)"
            errors.append(f"**{col}**: unknown value(s) {values} in {_rows(bad)}; "
                          f"allowed: {', '.join(options[col])}.")
        out[col] = mapped

    # Numeric attributes.
    for col in ("Tenure Months", "Monthly Charges"):
        values = pd.to_numeric(out[col], errors="coerce")
        bad = values.isna() | (values < 0)
        if bad.any():
            errors.append(f"**{col}**: needs a number of 0 or more in {_rows(bad)}.")
        out[col] = values
    total = pd.to_numeric(out["Total Charges"], errors="coerce")
    blank = out["Total Charges"].isna() | (out["Total Charges"].astype(str).str.strip() == "")
    bad = (total.isna() & ~blank) | (total < 0)
    if bad.any():
        errors.append(f"**Total Charges**: needs a number of 0 or more (or an empty cell) in {_rows(bad)}.")
    if errors:
        return ValidationResult(None, errors)

    # Blank Total Charges: estimate as tenure x monthly charges (0 for new customers).
    if blank.any():
        total[blank] = out.loc[blank, "Tenure Months"] * out.loc[blank, "Monthly Charges"]
        warnings.append(f"Total Charges was empty in {_rows(blank)}; estimated as tenure x monthly charges.")
    out["Total Charges"] = total

    # Values outside the training range are scored, but the model is extrapolating there.
    for col in config.NUMERIC_FEATURES:
        rng = options.get(col)
        if isinstance(rng, Mapping):
            outside = (out[col] < rng["min"]) | (out[col] > rng["max"])
            if outside.any():
                warnings.append(f"**{col}** is outside the training range ({rng['min']:g} to {rng['max']:g}) "
                                f"in {_rows(outside)}; treat those scores with care.")

    # Combinations that cannot occur in the training data.
    no_net = out["Internet Service"] == "No"
    clash = no_net & (out[INTERNET_ADDONS] != "No internet service").any(axis=1)
    clash |= ~no_net & (out[INTERNET_ADDONS] == "No internet service").any(axis=1)
    if clash.any():
        warnings.append(f"Internet add-ons do not match Internet Service in {_rows(clash)} "
                        "(use 'No internet service' exactly when Internet Service is No).")
    no_phone = out["Phone Service"] == "No"
    clash = (no_phone != (out["Multiple Lines"] == "No phone service"))
    if clash.any():
        warnings.append(f"Multiple Lines does not match Phone Service in {_rows(clash)} "
                        "(use 'No phone service' exactly when Phone Service is No).")
    return ValidationResult(out, [], warnings)


# ---------------------------------------------------------------------------
# Scoring and decisions
# ---------------------------------------------------------------------------
def score_customers(model, data: pd.DataFrame) -> pd.DataFrame:
    """Add churn_probability and risk_label; riskiest first; extra columns (e.g. a reference) first."""
    scored = data.copy()
    scored["churn_probability"] = model.predict_proba(data[config.FEATURES])
    scored["risk_label"] = [model.risk_label(p) for p in scored["churn_probability"]]
    scored = scored.sort_values("churn_probability", ascending=False, kind="stable")
    extra = [c for c in data.columns if c not in config.FEATURES]
    return scored[extra + ["churn_probability", "risk_label"] + config.FEATURES]


def format_probability(p: float) -> str:
    """Whole percent, but '<1%' / '>99%' at the extremes so a tiny risk never reads as exactly 0%."""
    if p < 0.01:
        return "<1%"
    if p > 0.99:
        return ">99%"
    return f"{p:.0%}"


def suggest_actions(customer: Mapping, drivers: pd.DataFrame) -> list[str]:
    """
    Rule-of-thumb retention ideas linked to the attribute groups that RAISE this customer's risk.

    `drivers` is ChurnExplainer.explain_one(): one row per attribute group with its SHAP
    contribution. Only groups that push the risk up by at least 10% of this customer's
    largest effect count, so weak effects do not produce long lists of ideas.
    """
    cutoff = 0.1 * drivers["contribution"].abs().max()
    raising = set(drivers.loc[drivers["contribution"] > cutoff, "feature"])
    ideas = []
    if "Contract" in raising and customer["Contract"] == "Month-to-month":
        ideas.append("Offer an incentive to move to a one- or two-year contract.")
    if "Tenure & total charges" in raising and customer["Tenure Months"] <= 12:
        ideas.append("Schedule an early-life check-in call; new customers leave most often.")
    if "Services & monthly charges" in raising:
        if customer["Internet Service"] == "Fiber optic":
            ideas.append("Review fibre pricing and service quality for this customer.")
        missing = [s for s in ("Tech Support", "Online Security") if customer[s] == "No"]
        if missing:
            ideas.append(f"Offer {' / '.join(missing)} at a discount; customers without them churn more often.")
        ideas.append("Check whether a cheaper plan fits the customer's actual usage.")
    if "Payment method" in raising and customer["Payment Method"] == "Electronic check":
        ideas.append("Encourage automatic payment (bank transfer or credit card).")
    if not ideas:
        ideas.append("No specific action suggested; keep the customer in the regular programme.")
    return ideas


def expected_call_value(probability, monthly_charges, offer_cost: float, months_kept: float,
                        save_rate: float) -> np.ndarray:
    """
    Expected net value of calling each customer with a retention offer.

    A real churner who accepts the offer (probability `save_rate`) stays and pays
    `months_kept` more months of their monthly charges; every call costs `offer_cost`
    whether or not the customer would have left.
    """
    p = np.asarray(probability, dtype=float)
    m = np.asarray(monthly_charges, dtype=float)
    return p * save_rate * months_kept * m - offer_cost


def compare_call_strategies(scored: pd.DataFrame, offer_cost: float, months_kept: float,
                            save_rate: float) -> pd.DataFrame:
    """Expected result of four ways to choose whom to call, from calibrated probabilities."""
    for name, value in (("offer_cost", offer_cost), ("months_kept", months_kept), ("save_rate", save_rate)):
        if value < 0:
            raise ValueError(f"{name} must not be negative")
    p = scored["churn_probability"].to_numpy(dtype=float)
    monthly = scored["Monthly Charges"].to_numpy(dtype=float)
    ev = expected_call_value(p, monthly, offer_cost, months_kept, save_rate)
    label = scored["risk_label"].to_numpy()
    plans = {
        "High risk only (call list)": label == "High",
        "High and Medium risk": np.isin(label, ["High", "Medium"]),
        "Everyone on the list": np.ones(len(p), dtype=bool),
        "Only where the expected value is positive": ev > 0,
    }
    rows = []
    for plan, mask in plans.items():
        churners = p[mask].sum()
        rows.append({
            "plan": plan,
            "customers_called": int(mask.sum()),
            "expected_churners_reached": churners,
            "expected_customers_saved": churners * save_rate,
            "offer_cost": mask.sum() * offer_cost,
            "revenue_kept": (p[mask] * save_rate * months_kept * monthly[mask]).sum(),
            "net_value": ev[mask].sum(),
        })
    return pd.DataFrame(rows)
