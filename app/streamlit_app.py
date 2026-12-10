"""
Churn Risk Assistant - Streamlit demo (KDD stage 5: putting the knowledge to use).

Run from the project root:
    streamlit run app/streamlit_app.py

Input : customer attributes typed into the form, or a CSV/Excel file of customers
Output: calibrated churn probability, risk label (High / Medium / Low), the
        attributes that raise or lower this customer's risk (SHAP), and a
        suggested retention action.

Requires models/final_model.joblib, produced by `python scripts/run_all.py`.
This is a prototype for a retention team, not a live production system.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config  # noqa: E402
from src.data import load_split  # noqa: E402
from src.explain import ChurnExplainer  # noqa: E402
from src.profiles import EXAMPLE_PROFILES  # noqa: E402
from src.scoring import (INTERNET_ADDONS, CustomerFileError, compare_call_strategies,  # noqa: E402
                         format_probability, read_customer_file, score_customers, suggest_actions,
                         validate_customers)

st.set_page_config(page_title="Churn Risk Assistant", page_icon="📉", layout="wide")

RAISE_COLOR, LOWER_COLOR = "#f47230", "#257de0"

# Two made-up customers for a quick demo (shared with scripts/05_explain_model.py).
PRESETS = EXAMPLE_PROFILES


# ---------------------------------------------------------------------------
# Loading (cached so the app stays fast)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading the model...")
def load_model_and_explainer():
    if not config.FINAL_MODEL_PATH.exists():
        return None, None
    model = joblib.load(config.FINAL_MODEL_PATH)
    if config.SHAP_BACKGROUND_PATH.exists():
        bg_enc = np.load(config.SHAP_BACKGROUND_PATH)["bg_enc"]
        return model, ChurnExplainer(model, background_encoded=bg_enc)
    if not config.RAW_DATA_PATH.exists():
        # Fetch the public dataset once (it is linked, not re-hosted).
        import runpy
        runpy.run_path(str(ROOT / "scripts" / "00_download_data.py"), run_name="__main__")
    X_train, _, _, _ = load_split()
    return model, ChurnExplainer(model, X_train)


@st.cache_data
def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def contribution_chart(drivers: pd.DataFrame, unit: str) -> alt.Chart:
    data = drivers.copy()
    data["label"] = data["feature"] + ": " + data["value"].astype(str)
    data["effect"] = data["contribution"].apply(lambda c: "Raises risk" if c > 0 else "Lowers risk")
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("contribution:Q", title=f"Contribution to churn score ({unit})"),
            y=alt.Y("label:N", sort=alt.EncodingSortField("contribution", op="max", order="descending"),
                    title=None, axis=alt.Axis(labelLimit=420)),
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                                         range=[RAISE_COLOR, LOWER_COLOR]),
                            legend=alt.Legend(title=None, orient="top")),
            tooltip=["feature", "value", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
        )
        .properties(height=36 * len(data) + 40)
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
model, explainer = load_model_and_explainer()
st.title("Churn Risk Assistant")
st.caption("Prototype for the retention team · IBM Telco Customer Churn sample data (fictional company)")

if model is None:
    st.error("No trained model found. From the project folder run:  `python scripts/run_all.py`")
    st.stop()

test_results = load_json(config.TEST_RESULTS_PATH)
opts = model.feature_options

with st.sidebar:
    st.header("How to read the result")
    st.markdown(
        f"""
- **Churn probability**: calibrated chance that this customer leaves this quarter.
- **High risk** (≥ {model.threshold_high:.0%}): call list. On held-out customers,
  about {test_results['test']['precision_at_threshold']:.0%} of the people flagged
  really left.
- **Medium risk** (≥ {model.threshold_medium:.0%}, the average churn rate): watch list.
- **Low risk**: below the average.
"""
        if test_results else "Run stage 04 to see test-set figures."
    )
    st.divider()
    st.markdown(f"**Model:** {model.name}")
    st.markdown(f"**Precision floor:** {model.precision_floor:.0%}")
    st.caption("Factors show what the model relies on, not proven causes of churn.")

tab_single, tab_batch, tab_model = st.tabs(["Score one customer", "Score a customer list", "About the model"])

# ---------------------------------------------------------------- Tab 1 ----
with tab_single:
    if "preset" not in st.session_state:
        st.session_state.preset = list(PRESETS)[0]
    pick = st.radio("Start from an example profile (all values can be changed):",
                    list(PRESETS), horizontal=True, key="preset")
    base = PRESETS[pick]

    def select(col, label=None, disabled=False, forced=None, depends_on=""):
        """Dropdown limited to the categories seen in training. `depends_on` is part of
        the widget key, so a dependent field resets when its parent field changes."""
        choices = opts[col]
        value = forced if forced is not None else base[col]
        return st.selectbox(label or col, choices, index=choices.index(value),
                            disabled=disabled, key=f"{pick}-{col}-{depends_on}")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.subheader("Account")
        tenure = st.slider("Tenure (months)", 0, 72, int(base["Tenure Months"]), key=f"{pick}-tenure")
        contract = select("Contract")
        monthly = st.number_input("Monthly charges ($)", 18.0, 120.0, float(base["Monthly Charges"]),
                                  step=0.5, key=f"{pick}-monthly")
        total = st.number_input("Total charges to date ($)", 0.0, 9000.0,
                                float(round(tenure * monthly, 2)), step=10.0,
                                help="Pre-filled as tenure x monthly charges; edit if known.",
                                key=f"{pick}-total-{tenure}-{monthly}")
        paperless = select("Paperless Billing")
        payment = select("Payment Method")
    with c2:
        st.subheader("Services")
        phone = select("Phone Service")
        lines = select("Multiple Lines", disabled=phone == "No", depends_on=phone,
                       forced="No phone service" if phone == "No" else
                       (base["Multiple Lines"] if base["Multiple Lines"] != "No phone service" else "No"))
        internet = select("Internet Service")
        addons = {}
        for col in INTERNET_ADDONS:
            no_net = internet == "No"
            default = base[col] if base[col] != "No internet service" else "No"
            addons[col] = select(col, disabled=no_net, depends_on=internet,
                                 forced="No internet service" if no_net else default)
    with c3:
        st.subheader("Customer")
        gender = select("Gender")
        senior = select("Senior Citizen")
        partner = select("Partner")
        dependents = select("Dependents")

    customer = {
        "Tenure Months": tenure, "Monthly Charges": monthly, "Total Charges": total,
        "Gender": gender, "Senior Citizen": senior, "Partner": partner, "Dependents": dependents,
        "Phone Service": phone, "Multiple Lines": lines, "Internet Service": internet, **addons,
        "Contract": contract, "Paperless Billing": paperless, "Payment Method": payment,
    }
    row = pd.DataFrame([customer])[config.FEATURES]

    prob = float(model.predict_proba(row)[0])
    label = model.risk_label(prob)
    drivers = explainer.explain_one(row, top_k=8)

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        badge = {"High": ":red-background[**HIGH RISK**]",
                 "Medium": ":orange-background[**MEDIUM RISK**]",
                 "Low": ":green-background[**LOW RISK**]"}[label]
        st.metric("Churn probability", format_probability(prob),
                  delta=f"{(prob - model.threshold_medium) * 100:+.0f} pts vs average customer",
                  delta_color="inverse")
        st.markdown(badge)
        st.markdown("**Suggested retention actions**")
        for idea in suggest_actions(customer, drivers):
            st.markdown(f"- {idea}")
    with r2:
        st.markdown("**Why this score?** Top factors for this customer")
        st.altair_chart(contribution_chart(drivers, explainer.unit), width="stretch")
        st.caption("Orange bars push the risk up, blue bars pull it down. "
                   "Bar length = size of the effect in the model's score. Related attributes are "
                   "grouped (e.g. monthly charges with the services that make up the bill), "
                   "because the model cannot separate their effects.")

# ---------------------------------------------------------------- Tab 2 ----
with tab_batch:
    st.markdown("Upload a CSV or Excel file with one row per customer and these columns:")
    st.code(", ".join(config.FEATURES), language=None)
    sample_path = ROOT / "app" / "sample_customers.csv"   # eight hypothetical customers
    st.download_button("Download an example file (8 hypothetical customers)", sample_path.read_text(),
                       "sample_customers.csv", "text/csv")
    st.caption("Extra columns (such as a customer reference) are kept in the output. Column names and "
               "values are matched ignoring upper/lower case. An empty Total Charges cell is estimated "
               "as tenure x monthly charges.")
    upload = st.file_uploader("Customer file", type=["csv", "xlsx"])
    scored = None
    if upload is not None:
        try:
            raw = read_customer_file(upload.name, upload.getvalue())
        except CustomerFileError as err:
            st.error(str(err))
            raw = None
        if raw is not None:
            check = validate_customers(raw, opts)
            if not check.ok:
                st.error("Please fix the file and upload it again:\n\n"
                         + "\n".join(f"- {p}" for p in check.errors))
            else:
                for note in check.warnings:
                    st.warning(note)
                scored = score_customers(model, check.data)

    if scored is not None:
        counts = scored["risk_label"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("High risk (call list)", int(counts.get("High", 0)))
        m2.metric("Medium risk (watch list)", int(counts.get("Medium", 0)))
        m3.metric("Low risk", int(counts.get("Low", 0)))
        st.dataframe(scored, width="stretch", hide_index=True, column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", format="percent", min_value=0.0, max_value=1.0),
            "risk_label": st.column_config.TextColumn("Risk"),
        })
        st.download_button("Download scored list", scored.round({"churn_probability": 4}).to_csv(index=False),
                           "scored_customers.csv", "text/csv")

        with st.expander("Is calling these customers worth it? (retention value estimate)", expanded=True):
            st.markdown(
                "Rough expected value of a retention campaign for **this list**. It uses the model's "
                "calibrated probabilities: among customers scored 40%, about 4 in 10 really leave. "
                "The three inputs below are **assumptions for you to set**, not results of this project."
            )
            a1, a2, a3 = st.columns(3)
            offer_cost = a1.number_input("Cost per call + offer ($)", 0.0, 1000.0, 20.0, step=5.0,
                                         help="Agent time plus the discount or gift, per customer called.")
            save_rate = a2.slider("Share of real churners the offer keeps", 0, 100, 30, step=5,
                                  format="%d%%", help="A guess; measure it with a small pilot campaign.") / 100
            months_kept = a3.number_input("Extra months a saved customer stays", 0.0, 60.0, 12.0, step=1.0,
                                          help="Revenue kept = monthly charges x these months.")
            plans = compare_call_strategies(scored, offer_cost, months_kept, save_rate)
            best = plans.loc[plans["net_value"].idxmax()]
            st.dataframe(plans, width="stretch", hide_index=True, column_config={
                "plan": st.column_config.TextColumn("Who to call"),
                "customers_called": st.column_config.NumberColumn("Calls"),
                "expected_churners_reached": st.column_config.NumberColumn("Churners reached", format="%.1f"),
                "expected_customers_saved": st.column_config.NumberColumn("Customers kept", format="%.1f"),
                "offer_cost": st.column_config.NumberColumn("Campaign cost", format="$%.0f"),
                "revenue_kept": st.column_config.NumberColumn("Revenue kept", format="$%.0f"),
                "net_value": st.column_config.NumberColumn("Net value", format="$%.0f"),
            })
            if best["net_value"] > 0:
                st.success(f"Best of these plans: **{best['plan']}**, expected net value "
                           f"${best['net_value']:,.0f} from {best['customers_called']} calls.")
            else:
                st.info("With these assumptions no campaign pays for itself; calling nobody is cheapest.")
            st.caption("Expected values, not guarantees: churners reached = sum of the called customers' "
                       "probabilities. A customer is worth calling when probability x share kept x months x "
                       "monthly charges is larger than the cost. The model's ranking is sound (test ROC-AUC "
                       "0.85), but the money figures are only as good as the three assumptions.")

# ---------------------------------------------------------------- Tab 3 ----
with tab_model:
    if test_results:
        t, ci = test_results["test"], test_results["test_ci95"]
        st.markdown(f"**Selected model:** {test_results['selected_variant']}  \n"
                    f"*Why:* {test_results['selection_reason']}")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Recall at 70% precision (test)", f"{t['recall_at_floor']:.1%}",
                  help=f"95% CI {ci['recall_at_floor'][0]:.1%} to {ci['recall_at_floor'][1]:.1%}")
        k2.metric("PR-AUC (test)", f"{t['pr_auc']:.3f}",
                  help=f"95% CI {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}")
        k3.metric("ROC-AUC (test)", f"{t['roc_auc']:.3f}",
                  help=f"95% CI {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}")
        k4.metric("Flagged as High risk", f"{t['flagged']} of {t['customers']}",
                  help=f"{t['true_positives']} of them really churned")
    if config.CV_RESULTS_PATH.exists():
        cv = pd.read_csv(config.CV_RESULTS_PATH)
        show = cv[["variant", "recall_at_floor_mean", "recall_at_floor_std", "pr_auc_mean",
                   "roc_auc_mean", "f1_mean"]].round(3)
        show.columns = ["Model | imbalance strategy", "Recall@70%P (mean)", "Recall@70%P (SD)",
                        "PR-AUC", "ROC-AUC", "F1 @ default"]
        st.markdown("**Cross-validation comparison (training set, 5 folds)**")
        st.dataframe(show, width="stretch", hide_index=True)
    for fig, caption in [("shap_importance.png", "What the model relies on most (SHAP)"),
                         ("test_cumulative_gains.png", "How many churners we reach by calling the riskiest first")]:
        path = config.FIGURES_DIR / fig
        if path.exists():
            st.image(str(path), caption=caption)
