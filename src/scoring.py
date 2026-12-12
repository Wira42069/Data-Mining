"""
Putting the model to use (KDD stage 5): everything the demo app does with a customer
list, kept out of the Streamlit file so it can be unit-tested (tests/test_scoring.py).

read_customer_file()      parse an uploaded CSV / Excel file, with clear error messages
validate_customers()      check columns, categories and numbers against the training data
estimate_monthly_charge() the monthly bill implied by a customer's services
score_customers()         calibrated churn probability and risk label, riskiest first
format_probability()      probability as text for the screen
suggest_actions()         retention ideas linked to the SHAP groups that raise the risk
expected_call_value()     expected net value of calling one customer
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
# Attributes the model does not use but a file may contain: Monthly Charges (used for the
# value estimate; estimated from the services when absent) and the two demographic
# attributes (kept in the output, never used for scoring).
OPTIONAL_COLUMNS = ["Monthly Charges"] + config.SENSITIVE_FEATURES
CHEAP_PLAN_LIMIT = 30.0  # $/month: below this a "cheaper plan" suggestion makes no sense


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
    if suffix not in ("csv", "xlsx"):
        raise CustomerFileError("Please upload a .csv or .xlsx file.")
    try:
        if suffix == "csv":
            df = pd.read_csv(io.StringIO(_decode(data)), sep=None, engine="python", dtype=str)
        else:
            df = pd.read_excel(io.BytesIO(data), dtype=str)
    except CustomerFileError:
        raise
    except pd.errors.EmptyDataError:
        raise CustomerFileError("The file has no columns or rows.") from None
    except Exception as err:  # malformed CSV, corrupt or password-protected Excel file, ...
        raise CustomerFileError(f"The file could not be read ({type(err).__name__}). "
                                "Check that it is a valid CSV or Excel file.") from None
    df.columns = [str(c).strip() for c in df.columns]
    # pandas renames a repeated header "Contract" to "Contract.1"; report it instead.
    repeated = sorted({m.group(1) for c in df.columns if (m := re.fullmatch(r"(.+)\.\d+", c))
                       and m.group(1) in df.columns})
    if repeated:
        raise CustomerFileError(f"Column(s) appear more than once: {', '.join(repeated)}.")
    df = df.dropna(how="all")
    if df.empty:
        raise CustomerFileError("The file has a header but no customer rows.")
    if len(df) > max_rows:
        raise CustomerFileError(f"The file has {len(df):,} rows; the demo accepts at most {max_rows:,}.")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Monthly bill from the services
# ---------------------------------------------------------------------------
def estimate_monthly_charge(customers) -> np.ndarray | float:
    """
    Monthly bill implied by the services (config.SERVICE_PRICES, fitted on the training
    data: R^2 = 0.999, typical error about $1). Accepts one customer (mapping) or a DataFrame.
    """
    if isinstance(customers, pd.DataFrame):
        total = np.zeros(len(customers))
        for (col, level), price in config.SERVICE_PRICES.items():
            total += (customers[col] == level).to_numpy() * price
        return total
    return float(sum(price for (col, level), price in config.SERVICE_PRICES.items()
                     if customers[col] == level))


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
    rows = [str(i + 2) for i in np.flatnonzero(np.asarray(mask))]
    shown = rows[:5] + (["..."] if len(rows) > 5 else [])
    return f"row{'s' if len(rows) > 1 else ''} {', '.join(shown)}"


def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def validate_customers(df: pd.DataFrame, options: Mapping[str, object]) -> ValidationResult:
    """
    Check an uploaded list against the categories and ranges the model saw in training.

    `options` is ChurnRiskModel.feature_options: the allowed levels of every categorical
    attribute and min / max / median of every numeric one. Column names and category
    values are matched ignoring case, extra spaces and underscores ("tenure_months", "yes").
    The 16 model attributes are required; Monthly Charges, Gender and Senior Citizen are
    optional (Monthly Charges is estimated from the services when missing).
    """
    errors, warnings = [], []
    out = df.copy()

    # Column names: accept case / space / underscore differences.
    known = config.FEATURES + OPTIONAL_COLUMNS
    canonical = {_key(c): c for c in known}
    targets = [canonical.get(_key(c)) for c in out.columns]
    clashes = sorted({t for t in targets if t is not None and targets.count(t) > 1})
    if clashes:
        return ValidationResult(None, [f"Column(s) given more than once (after ignoring case and spaces): "
                                       f"{', '.join(clashes)}."])
    out = out.rename(columns={c: t for c, t in zip(out.columns, targets) if t is not None and c != t})
    missing = [c for c in config.FEATURES if c not in out.columns]
    if missing:
        return ValidationResult(None, [f"Missing column(s): {', '.join(missing)}."])

    # Categorical attributes: values must be levels seen in training.
    categorical = config.CATEGORICAL_FEATURES + [c for c in config.SENSITIVE_FEATURES if c in out.columns]
    for col in categorical:
        allowed = {_key(v): v for v in options[col]}
        raw = out[col].fillna("").astype(str).str.strip()
        mapped = raw.map(lambda v: allowed.get(_key(v)))
        bad = mapped.isna()
        if col in config.SENSITIVE_FEATURES:
            bad &= raw != ""          # optional extras may be blank
        if bad.any():
            values = ", ".join(sorted(set(raw[bad]))[:5]) or "(blank)"
            errors.append(f"**{col}**: unknown value(s) {values} in {_rows(bad)}; "
                          f"allowed: {', '.join(options[col])}.")
        out[col] = mapped

    # Numeric attributes: finite numbers of 0 or more.
    def number(col: str, allow_blank: bool) -> pd.Series:
        text = out[col] if col in out.columns else pd.Series([None] * len(out), index=out.index)
        blank = _blank(text)
        values = pd.to_numeric(text, errors="coerce")
        bad = (~blank & (values.isna() | ~np.isfinite(values.fillna(0)) | (values < 0)))
        if not allow_blank:
            bad |= blank
        if bad.any():
            errors.append(f"**{col}**: needs a number of 0 or more{' (or an empty cell)' if allow_blank else ''} "
                          f"in {_rows(bad)}.")
        return values.where(~blank)

    tenure = number("Tenure Months", allow_blank=False)
    monthly = number("Monthly Charges", allow_blank=True)
    total = number("Total Charges", allow_blank=True)
    if errors:
        return ValidationResult(None, errors)
    out["Tenure Months"] = tenure

    # Monthly Charges is not used by the model; estimate it from the services when absent.
    estimate = estimate_monthly_charge(out)
    if "Monthly Charges" not in out.columns:
        warnings.append("No Monthly Charges column: the monthly bill was estimated from the services "
                        "(used only for the value estimate, not for the churn score).")
    elif monthly.isna().any():
        warnings.append(f"Monthly Charges was empty in {_rows(monthly.isna())}; estimated from the services.")
    out["Monthly Charges"] = monthly.fillna(pd.Series(estimate, index=out.index))

    # Blank Total Charges: estimate as tenure x monthly bill (0 for new customers).
    blank_total = total.isna()
    if blank_total.any():
        warnings.append(f"Total Charges was empty in {_rows(blank_total)}; estimated as tenure x monthly charges.")
    out["Total Charges"] = total.fillna(out["Tenure Months"] * out["Monthly Charges"])

    # Values outside the training range are scored, but the model is extrapolating there.
    for col in config.ALL_NUMERIC_FEATURES:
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
    features = list(getattr(model, "features", config.FEATURES))
    scored = data.copy()
    scored["churn_probability"] = model.predict_proba(data[features])
    scored["risk_label"] = [model.risk_label(p) for p in scored["churn_probability"]]
    scored = scored.sort_values("churn_probability", ascending=False, kind="stable")
    attributes = [c for c in config.ALL_FEATURES if c in data.columns]
    extra = [c for c in data.columns if c not in attributes]
    return scored[extra + ["churn_probability", "risk_label"] + attributes]


def format_probability(p: float) -> str:
    """Whole percent, but '<1%' / '>99%' at the extremes so a tiny risk never reads as exactly 0%."""
    if p < 0.01:
        return "<1%"
    if p > 0.99:
        return ">99%"
    return f"{p:.0%}"


def suggest_actions(customer: Mapping, drivers: pd.DataFrame, risk_label: str = "High") -> list[str]:
    """
    Rule-of-thumb retention ideas linked to the attribute groups that RAISE this customer's risk.

    `drivers` is ChurnExplainer.explain_one(): one row per attribute group with its SHAP
    contribution. Only groups that push the risk up by at least 10% of this customer's
    largest effect count, so weak effects do not produce long lists of ideas.
    Low-risk customers get no call: the offer would mostly go to people who stay anyway.
    """
    if risk_label == "Low":
        return ["Low risk: no call needed. Keep the customer in the regular programme."]
    largest = drivers["contribution"].abs().max() if len(drivers) else 0.0
    cutoff = 0.1 * largest
    raising = set(drivers.loc[drivers["contribution"] > cutoff, "feature"]) if largest > 0 else set()
    monthly = customer.get("Monthly Charges")
    monthly = estimate_monthly_charge(customer) if monthly is None or pd.isna(monthly) else float(monthly)
    ideas = []
    if "Contract" in raising and customer["Contract"] == "Month-to-month":
        ideas.append("Offer an incentive to move to a one- or two-year contract.")
    if "Tenure & total charges" in raising and customer["Tenure Months"] <= 12:
        ideas.append("Schedule an early-life check-in call; new customers leave most often.")
    if "Services" in raising:
        if customer["Internet Service"] == "Fiber optic":
            ideas.append("Review fibre pricing and service quality for this customer.")
        missing = [s for s in ("Tech Support", "Online Security")
                   if customer["Internet Service"] != "No" and customer[s] == "No"]
        if missing:
            ideas.append(f"Offer {' / '.join(missing)} at a discount; customers without them churn more often.")
        if monthly > CHEAP_PLAN_LIMIT:
            ideas.append("Check whether a cheaper plan fits the customer's actual usage.")
    if "Payment method" in raising and customer["Payment Method"] == "Electronic check":
        ideas.append("Encourage automatic payment (bank transfer or credit card).")
    if not ideas:
        ideas.append("No specific action suggested by the main risk factors; a general check-in call is enough.")
    if risk_label == "Medium":
        ideas.insert(0, "Medium risk: watch list. Use low-cost contact (email or app message) before a call.")
    return ideas


# ---------------------------------------------------------------------------
# Value of a retention campaign
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CampaignAssumptions:
    """
    Assumptions of the value estimate. They are NOT results of this project: the
    defaults are round illustrative numbers for the team to replace with their own.

    call_cost              agent time per customer called ($)
    offer_cost             cost of the retention offer when it is accepted ($)
    gross_margin           share of the monthly bill that is profit (0-1)
    save_rate              share of real churners who accept and then stay (0-1)
    months_kept            extra months a saved customer stays
    non_churn_accept_rate  share of customers who would have stayed anyway but still
                           take the offer when called (0-1): wasted offers
    """
    call_cost: float = 15.0
    offer_cost: float = 60.0
    gross_margin: float = 0.50
    save_rate: float = 0.30
    months_kept: float = 12.0
    non_churn_accept_rate: float = 0.60

    def __post_init__(self):
        for name in ("call_cost", "offer_cost", "months_kept"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite number of 0 or more")
        for name in ("gross_margin", "save_rate", "non_churn_accept_rate"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def expected_call_value(probability, monthly_charges, assumptions: CampaignAssumptions | None = None) -> np.ndarray:
    """
    Expected net value of calling each customer with a retention offer:

        EV = p * s * (margin * months * monthly - offer)   a churner is saved
           - (1 - p) * a * offer                           a stayer takes the offer anyway
           - call                                          every call costs agent time

    p = calibrated churn probability, s = save rate, a = non-churner acceptance rate.
    """
    a = assumptions or CampaignAssumptions()
    p = np.asarray(probability, dtype=float)
    m = np.asarray(monthly_charges, dtype=float)
    if np.any((p < 0) | (p > 1)) or not np.all(np.isfinite(p)):
        raise ValueError("probabilities must be between 0 and 1")
    if np.any(m < 0) or not np.all(np.isfinite(m)):
        raise ValueError("monthly charges must be finite and 0 or more")
    saved_value = a.gross_margin * a.months_kept * m - a.offer_cost
    return p * a.save_rate * saved_value - (1 - p) * a.non_churn_accept_rate * a.offer_cost - a.call_cost


def compare_call_strategies(scored: pd.DataFrame, assumptions: CampaignAssumptions | None = None) -> pd.DataFrame:
    """Expected result of four ways to choose whom to call, from calibrated probabilities."""
    a = assumptions or CampaignAssumptions()
    p = scored["churn_probability"].to_numpy(dtype=float)
    monthly = scored["Monthly Charges"].to_numpy(dtype=float)
    ev = expected_call_value(p, monthly, a)
    label = scored["risk_label"].to_numpy()
    plans = {
        "High risk only (call list)": label == "High",
        "High and Medium risk": np.isin(label, ["High", "Medium"]),
        "Everyone on the list": np.ones(len(p), dtype=bool),
        "Only where the expected value is positive": ev > 0,
    }
    rows = []
    for plan, mask in plans.items():
        pm, mm = p[mask], monthly[mask]
        saved = (pm * a.save_rate).sum()
        offers = saved + ((1 - pm) * a.non_churn_accept_rate).sum()
        rows.append({
            "plan": plan,
            "customers_called": int(mask.sum()),
            "expected_churners_reached": pm.sum(),
            "expected_customers_saved": saved,
            "offers_accepted": offers,
            "campaign_cost": mask.sum() * a.call_cost + offers * a.offer_cost,
            "margin_kept": (pm * a.save_rate * a.gross_margin * a.months_kept * mm).sum(),
            "net_value": ev[mask].sum(),
        })
    return pd.DataFrame(rows)
