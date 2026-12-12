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
from src.scoring import (INTERNET_ADDONS, CampaignAssumptions, CustomerFileError,  # noqa: E402
                         compare_call_strategies, estimate_monthly_charge, format_probability,
                         read_customer_file, score_customers, suggest_actions, validate_customers)

st.set_page_config(page_title="Churn Risk Assistant", page_icon="📉", layout="wide")

RAISE_COLOR, LOWER_COLOR = "#f47230", "#257de0"
SAMPLE_PATH = ROOT / "app" / "sample_customers.csv"   # 25 hypothetical customers
MAX_EXPLAINED_ROWS = 1000                             # SHAP for the top of a long list only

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
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def contribution_chart(drivers: pd.DataFrame, unit: str) -> alt.Chart:
    data = drivers.copy()
    data["label"] = data["feature"] + ": " + data["value"].astype(str)
    data["effect"] = data["direction"].str.capitalize()
    return (
        alt.Chart(data)
        .mark_bar(cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("contribution:Q", title=f"Contribution to churn score ({unit})",
                    scale=alt.Scale(nice=True, padding=12)),
            # One label per bar: a fixed step per row and no overlap pruning (Vega hid every other label).
            y=alt.Y("label:N", sort=alt.EncodingSortField("contribution", op="max", order="descending"),
                    title=None, axis=alt.Axis(labelLimit=360, labelOverlap=False)),
            # The caption under the chart names the colours, so no legend (it was clipped on narrow layouts).
            color=alt.Color("effect:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk", "Neutral"],
                                                         range=[RAISE_COLOR, LOWER_COLOR, "#9aa0a6"]),
                            legend=None),
            tooltip=["feature", "value", alt.Tooltip("contribution:Q", format="+.3f"), "effect"],
        )
        .properties(height=alt.Step(34), padding={"left": 8, "right": 24, "top": 8, "bottom": 8})
    )


def top_drivers(explainer: ChurnExplainer, data: pd.DataFrame) -> pd.Series:
    """Name of the attribute group that raises each customer's risk the most."""
    groups = explainer.group_shap(data)
    top = groups.idxmax(axis=1)
    return top.where(groups.max(axis=1) > 0, "(nothing raises the risk)")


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
  {test_results['test']['precision_at_threshold']:.0%} of the people flagged really left.
- **Medium risk** (≥ {model.threshold_medium:.0%}, the average churn rate): watch list.
- **Low risk**: below the average; no call.
"""
        if test_results else "Run stage 04 to see test-set figures."
    )
    st.divider()
    st.markdown(f"**Model:** {model.name}")
    st.markdown(f"**Uses {len(model.features)} attributes** (not gender, senior status or the monthly bill)")
    st.caption("Factors show what the model relies on, not proven causes of churn.")

tab_single, tab_batch, tab_model = st.tabs(["Score one customer", "Score a customer list", "About the model"])

# ---------------------------------------------------------------- Tab 1 ----
with tab_single:
    if "preset" not in st.session_state:
        st.session_state.preset = list(PRESETS)[0]
    pick = st.radio("Start from an example profile (all values can be changed):",
                    list(PRESETS), horizontal=True, key="preset")
    base = PRESETS[pick]

    def select(col, label=None, disabled=False, forced=None, depends_on="", choices=None):
        """Dropdown limited to the categories seen in training. `depends_on` is part of
        the widget key, so a dependent field resets when its parent field changes."""
        choices = choices or opts[col]
        value = forced if forced is not None else base[col]
        value = value if value in choices else choices[0]
        return st.selectbox(label or col, choices, index=choices.index(value),
                            disabled=disabled, key=f"{pick}-{col}-{depends_on}")

    left, right = st.columns([5, 6], gap="large")
    with left:
        a1, a2 = st.columns(2)
        with a1:
            st.markdown("**Account**")
            tenure = st.slider("Tenure (months)", 0, 72, int(base["Tenure Months"]), key=f"{pick}-tenure")
            contract = select("Contract")
            paperless = select("Paperless Billing")
            payment = select("Payment Method")
            partner = select("Partner")
            dependents = select("Dependents")
        with a2:
            st.markdown("**Services**")
            internet = select("Internet Service")
            no_net = internet == "No"
            # Every customer has phone or internet service: without internet, phone is required.
            phone = select("Phone Service", disabled=no_net, depends_on=internet,
                           forced="Yes" if no_net else None)
            lines = select("Multiple Lines", disabled=phone == "No", depends_on=phone,
                           forced="No phone service" if phone == "No" else
                           (base["Multiple Lines"] if base["Multiple Lines"] != "No phone service" else "No"),
                           choices=None if phone == "No" else [c for c in opts["Multiple Lines"]
                                                               if c != "No phone service"])
            addons = {}
            for col in INTERNET_ADDONS:
                default = base[col] if base[col] != "No internet service" else "No"
                addons[col] = select(col, disabled=no_net, depends_on=internet,
                                     forced="No internet service" if no_net else default,
                                     choices=None if no_net else [c for c in opts[col]
                                                                  if c != "No internet service"])

        services = {"Phone Service": phone, "Multiple Lines": lines, "Internet Service": internet, **addons}
        monthly = estimate_monthly_charge(services)
        total = st.number_input(
            "Total charges to date ($)", 0.0, 9000.0, float(round(tenure * monthly, 2)), step=10.0,
            help="Pre-filled as tenure x the monthly bill; edit if known.",
            key=f"{pick}-total-{tenure}-{monthly}")
        st.caption(f"Monthly bill for these services: **${monthly:,.0f}** (estimated from the price list; "
                   "the model uses the services themselves, not the bill).")

    customer = {
        "Tenure Months": tenure, "Monthly Charges": monthly, "Total Charges": total,
        "Partner": partner, "Dependents": dependents, **services,
        "Contract": contract, "Paperless Billing": paperless, "Payment Method": payment,
    }
    row = pd.DataFrame([customer])[model.features]
    prob = float(model.predict_proba(row)[0])
    label = model.risk_label(prob)
    drivers = explainer.explain_one(row, top_k=6)

    with right:
        badge = {"High": ":red-background[**HIGH RISK**] · call list",
                 "Medium": ":orange-background[**MEDIUM RISK**] · watch list",
                 "Low": ":green-background[**LOW RISK**] · no call"}[label]
        m1, m2 = st.columns([1, 2])
        m1.metric("Churn probability", format_probability(prob),
                  delta=f"{(prob - model.threshold_medium) * 100:+.0f} pts vs average",
                  delta_color="inverse")
        with m2:
            st.markdown(badge)
            for idea in suggest_actions(customer, drivers, label):
                st.markdown(f"- {idea}")
        st.markdown("**Why this score?** Main factors for this customer")
        st.altair_chart(contribution_chart(drivers, explainer.unit), width="stretch")
        st.caption("Orange bars push the risk up, blue bars pull it down, grey bars barely move it; bar length is the size of the "
                   "effect on the model's score. Related attributes are grouped (e.g. all services together).")

# ---------------------------------------------------------------- Tab 2 ----
with tab_batch:
    st.markdown("Upload a CSV or Excel file with one row per customer. Required columns:")
    st.code(", ".join(model.features), language=None)
    st.caption("Optional: Monthly Charges (estimated from the services when missing; used only for the value "
               "estimate), Gender and Senior Citizen (kept in the output, never used for scoring), and any "
               "reference column. Column names and values are matched ignoring case. An empty Total Charges "
               "cell is estimated as tenure x monthly charges.")
    b1, b2 = st.columns([1, 1])
    if b1.button("Load the example list (25 hypothetical customers)"):
        st.session_state["batch_file"] = (SAMPLE_PATH.name, SAMPLE_PATH.read_bytes())
    b2.download_button("Download the example file", SAMPLE_PATH.read_bytes(), "sample_customers.csv", "text/csv")
    upload = st.file_uploader("Customer file", type=["csv", "xlsx"])
    if upload is not None:
        st.session_state["batch_file"] = (upload.name, upload.getvalue())

    scored = None
    if "batch_file" in st.session_state:
        name, payload = st.session_state["batch_file"]
        st.caption(f"Scoring: {name}")
        try:
            raw = read_customer_file(name, payload)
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
                explain_rows = scored[scored["risk_label"] != "Low"].head(MAX_EXPLAINED_ROWS)
                scored.insert(scored.columns.get_loc("risk_label") + 1, "top_risk_factor", "")
                if len(explain_rows):
                    scored.loc[explain_rows.index, "top_risk_factor"] = top_drivers(explainer, explain_rows)

    if scored is not None:
        counts = scored["risk_label"].value_counts()
        m1, m2, m3 = st.columns(3)
        m1.metric("High risk (call list)", int(counts.get("High", 0)))
        m2.metric("Medium risk (watch list)", int(counts.get("Medium", 0)))
        m3.metric("Low risk", int(counts.get("Low", 0)))
        tiers = st.multiselect("Show risk tiers", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        shown = scored[scored["risk_label"].isin(tiers)]
        st.dataframe(shown, width="stretch", hide_index=True, column_config={
            "churn_probability": st.column_config.ProgressColumn(
                "Churn probability", format="percent", min_value=0.0, max_value=1.0),
            "risk_label": st.column_config.TextColumn("Risk"),
            "top_risk_factor": st.column_config.TextColumn(
                "Top risk factor", help="Attribute group that raises this customer's risk the most (SHAP); "
                                        "shown for High and Medium risk."),
            "Monthly Charges": st.column_config.NumberColumn("Monthly Charges", format="$%.2f"),
        })
        d1, d2 = st.columns(2)
        d1.download_button("Download the High-risk call list",
                           scored[scored["risk_label"] == "High"].round({"churn_probability": 4}).to_csv(index=False),
                           "call_list_high_risk.csv", "text/csv")
        d2.download_button("Download the full scored list", scored.round({"churn_probability": 4}).to_csv(index=False),
                           "scored_customers.csv", "text/csv")

        with st.expander("Is calling these customers worth it? (retention value estimate)", expanded=True):
            st.markdown(
                "Rough expected value of a retention campaign for **this list**, from the model's calibrated "
                "probabilities (among customers scored 40%, about 4 in 10 really leave). The inputs are "
                "**assumptions for you to set**, not results of this project."
            )
            d = CampaignAssumptions()
            c1, c2, c3 = st.columns(3)
            call_cost = c1.number_input("Cost of one call ($)", 0.0, 500.0, d.call_cost, step=5.0,
                                        help="Agent time per customer called.")
            offer_cost = c2.number_input("Cost of the offer when accepted ($)", 0.0, 1000.0, d.offer_cost,
                                         step=10.0, help="Discount or gift, paid only when the customer takes it.")
            margin = c3.slider("Profit margin on the monthly bill", 0, 100, int(d.gross_margin * 100), step=5,
                               format="%d%%") / 100
            c4, c5, c6 = st.columns(3)
            save_rate = c4.slider("Share of real churners the offer keeps", 0, 100, int(d.save_rate * 100),
                                  step=5, format="%d%%", help="A guess; measure it with a small pilot.") / 100
            accept = c5.slider("Share of loyal customers who take the offer anyway", 0, 100,
                               int(d.non_churn_accept_rate * 100), step=5, format="%d%%",
                               help="Offers to people who would have stayed are wasted money.") / 100
            months_kept = c6.number_input("Extra months a saved customer stays", 0.0, 60.0, d.months_kept, step=1.0)
            assumptions = CampaignAssumptions(call_cost=call_cost, offer_cost=offer_cost, gross_margin=margin,
                                              save_rate=save_rate, months_kept=months_kept,
                                              non_churn_accept_rate=accept)
            plans = compare_call_strategies(scored, assumptions)
            best = plans.loc[plans["net_value"].idxmax()]
            st.dataframe(plans, width="stretch", hide_index=True, column_config={
                "plan": st.column_config.TextColumn("Who to call"),
                "customers_called": st.column_config.NumberColumn("Calls"),
                "expected_churners_reached": st.column_config.NumberColumn("Churners reached", format="%.1f"),
                "expected_customers_saved": st.column_config.NumberColumn("Customers kept", format="%.1f"),
                "offers_accepted": st.column_config.NumberColumn("Offers taken", format="%.1f"),
                # "dollar" puts the minus sign before the $ and adds thousands separators.
                "campaign_cost": st.column_config.NumberColumn("Campaign cost", format="dollar"),
                "margin_kept": st.column_config.NumberColumn("Profit kept", format="dollar"),
                "net_value": st.column_config.NumberColumn("Net value", format="dollar"),
            })
            if best["net_value"] > 0:
                st.success(f"Best of these plans: **{best['plan']}**, expected net value "
                           f"${best['net_value']:,.0f} from {best['customers_called']} calls.")
            else:
                st.info("With these assumptions no campaign pays for itself; calling nobody is cheapest.")
            auc = test_results["test"]["roc_auc"] if test_results else float("nan")
            st.caption("Expected values, not guarantees. Per customer: probability x share kept x (margin x months "
                       "x monthly bill - offer) - (1 - probability) x share of loyal customers taking the offer x "
                       f"offer - call cost. The model's ranking is sound (test ROC-AUC {auc:.2f}), but the money "
                       "figures are only as good as the assumptions.")

# ---------------------------------------------------------------- Tab 3 ----
with tab_model:
    if test_results:
        t, ci = test_results["test"], test_results["test_ci95"]
        cal = test_results.get("test_calibration", {})
        st.markdown(f"**Selected model:** {test_results['selected_variant']}  \n"
                    f"*Why:* {test_results['selection_reason']}")
        st.markdown("**Held-out test set** (1,409 customers; 95% bootstrap intervals). The same test set was also "
                    "used for the version 1 model, so this is not a fully untouched estimate (see the report).")
        k1, k2, k3 = st.columns(3)
        k1.metric("Recall at the frozen threshold", f"{t['recall_at_threshold']:.1%}")
        k1.caption(f"95% CI {ci['recall_at_threshold'][0]:.1%} to {ci['recall_at_threshold'][1]:.1%} · "
                   f"precision {t['precision_at_threshold']:.1%}. This is what the call list delivers.")
        k2.metric("Best recall at ≥70% precision", f"{t['recall_at_floor']:.1%}")
        k2.caption(f"95% CI {ci['recall_at_floor'][0]:.1%} to {ci['recall_at_floor'][1]:.1%}. Uses the test "
                   "labels to place the threshold, so it is an upper bound.")
        k3.metric("Flagged as High risk", f"{t['flagged']} of {t['customers']}")
        k3.caption(f"{t['true_positives']} of them really churned, out of {t['churners']} churners.")
        k4, k5, k6, k7 = st.columns(4)
        k4.metric("ROC-AUC", f"{t['roc_auc']:.3f}")
        k4.caption(f"95% CI {ci['roc_auc'][0]:.3f} to {ci['roc_auc'][1]:.3f}")
        k5.metric("PR-AUC", f"{t['pr_auc']:.3f}")
        k5.caption(f"95% CI {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}")
        if cal:
            k6.metric("Brier score", f"{cal['brier']:.3f}")
            k6.caption("Mean squared error of the probabilities (lower is better)")
            k7.metric("Calibration error (ECE)", f"{cal['ece']:.3f}")
            k7.caption("Average gap between predicted and observed churn rate")
    if config.CV_RESULTS_PATH.exists():
        cv = pd.read_csv(config.CV_RESULTS_PATH)
        cols = ["variant", "recall_at_floor_mean", "recall_at_floor_std", "pr_auc_mean", "roc_auc_mean",
                "precision_mean", "recall_mean", "f1_mean"]
        show = cv[cols].round(3)
        show.columns = ["Model | imbalance strategy", "Recall@70%P (mean)", "Recall@70%P (SD)", "PR-AUC",
                        "ROC-AUC", "Precision @ default", "Recall @ default", "F1 @ default"]
        st.markdown("**Cross-validation comparison (training set, 5 folds, all 17 variants + 2 baselines)**")
        st.dataframe(show, width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in show.columns[1:]})
    for fig, caption in [("shap_importance.png", "What the model relies on most (SHAP)"),
                         ("test_calibration.png", "Calibration on the test set"),
                         ("test_cumulative_gains.png", "How many churners we reach by calling the riskiest first")]:
        path = config.FIGURES_DIR / fig
        if path.exists():
            st.image(str(path), caption=caption)
