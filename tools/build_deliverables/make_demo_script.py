"""Write docs/demo_video_script.md from the pipeline outputs. Usage: python make_demo_script.py <project_root>"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
TAB = ROOT / "reports" / "tables"
q = json.loads((TAB / "data_quality.json").read_text())
fz = json.loads((ROOT / "reports" / "frozen_criteria.json").read_text())
tr = json.loads((ROOT / "reports" / "test_results.json").read_text())
gains = pd.read_csv(TAB / "test_gains.csv").set_index("top_share_contacted")
imp = pd.read_csv(TAB / "shap_group_importance.csv")
prof = pd.read_csv(TAB / "shap_example_profiles.csv")
t = tr["test"]
pa = prof[prof.profile.str.startswith("Profile A")].iloc[0]
pb = prof[prof.profile.str.startswith("Profile B")].iloc[0]
sel = tr["selected_variant"].replace(" | ", " with ")
top = tr["top_cv_variant"].replace(" | ", " with ")
tie = not tr["top_beats_lr_by_margin"]
words = {"Tenure & total charges": "tenure", "Services & monthly charges": "the services a customer has",
         "Contract": "the contract type", "Partner & dependents": "whether they have a partner or dependents"}
feats = [words.get(g, g.lower()) for g in imp.group.head(4)]
feats_txt = ", ".join(feats[:-1]) + " and " + feats[-1]

# What-if used in the live demo: Profile A on a two-year contract with automatic card payment.
# Needs the project's virtual environment (it loads the saved model).
sys.path.insert(0, str(ROOT))
import joblib  # noqa: E402
from src import config  # noqa: E402
from src.profiles import profiles_frame  # noqa: E402
_model = joblib.load(config.FINAL_MODEL_PATH)
_a = profiles_frame().iloc[[0]].copy()
_a["Contract"], _a["Payment Method"] = "Two year", "Credit card (automatic)"
whatif_p = float(_model.predict_proba(_a)[0])
whatif_label = _model.risk_label(whatif_p)


def pshow(p):
    return f"{p:.0%}" if p >= 0.01 else "under 1%"

text = f"""# Demo Video Script (about 7 minutes)

Narrated walkthrough for the 20% demo-video component. Every number below comes from the
pipeline outputs (`reports/test_results.json`, `reports/tables/`). Record the screen at 1080p
with the slides on one side and the Streamlit app ready in a browser tab. Adjust timings to the
length your lecturer requires.

**Before recording**

1. `streamlit run app/streamlit_app.py` and open <http://localhost:8501>; wait until the
   first prediction has loaded once (the model is cached after that).
2. Have `app/sample_customers.csv` ready to upload.
3. Close notifications; zoom the browser to 110–125% so text is readable in the video.
4. Decide who speaks each part (suggested split for five speakers below).

---

## 0:00 – 0:40 · Problem (Speaker 1, slides 1–2)

> "Hi, we are Group [X]. Our client is the retention team of a telecom company. Last quarter
> {q['churned']:,} of {q['rows']:,} customers left, that is {q['churn_rate']:.1%}. The team cannot call
> everyone, so our question is: **who should they call first?** Every call to a customer who would
> have stayed wastes an offer, and every churner we miss is lost revenue."

## 0:40 – 1:30 · Data and approach (Speaker 2, slides 3–4)

> "We used the IBM Telco Customer Churn sample data and followed the KDD process. We removed
> identifiers, location fields and four columns that leak the answer, such as the churn score and
> the churn reason, which leaves 19 attributes. We set aside 20% of customers as a test set that we
> touched only once, at the very end.
> In the data, month-to-month customers and customers in their first months churn the most."

*Show slide 4 (contract and tenure charts).*

## 1:30 – 2:30 · How we judge models (Speaker 3, slide 5)

> "Accuracy would fool us: a model that says nobody leaves is {1 - q['churn_rate']:.0%} accurate and catches no
> one. So we used the retention team's own rule: call customers from the top of the risk list
> while at least 7 in 10 calls reach a real churner, and catch as many churners as possible.
> That is **recall at 70% precision**. We froze this rule, a noise margin of
> {fz['min_improvement_margin'] * 100:.1f} points and the selection rule **before** tuning any model."

## 2:30 – 3:30 · Comparison and selection (Speaker 3, slides 6–7)

> "We tuned six models with three ways of handling class imbalance, 17 variants, all on the same
> five folds. The best was {top}, catching {tr['cv_recall_at_floor_top']:.0%} of churners in
> cross-validation. """ + (f"""But plain Logistic Regression was only {tr['gain_top_vs_lr'] * 100:.1f} points behind,
> well inside the noise margin. So by our frozen rule this is a tie, and we chose the model that is
> easiest to explain: **{sel}**.""" if tie else f"""It beat plain Logistic Regression by more than the margin, so we
> selected **{sel}**.""") + f""""

## 3:30 – 4:30 · Results on unseen customers (Speaker 4, slides 8–9)

> "On {t['customers']:,} customers the model had never seen, it flagged {t['flagged']} as high risk.
> {t['true_positives']} of them really left, which is {t['precision_at_threshold']:.0%} precision, and they are
> {t['recall_at_threshold']:.0%} of all churners. If the team can only call a fixed number of people, the
> riskiest 20% of customers contain {gains.loc[0.2, 'share_of_churners_reached']:.0%} of all churners,
> {gains.loc[0.2, 'lift']:.1f} times better than a random list."

## 4:30 – 6:15 · Live demo (Speaker 5, slide 12 → browser)

1. **Score one customer.** Choose example *Profile A – new fibre customer*.
   > "This customer is three months in, month-to-month, fibre, paying by electronic check. The
   > model gives a {pa.churn_probability:.0%} churn probability, {pa.risk_label} risk. The chart shows why: the
   > orange bars push risk up. The suggestions turn these reasons into actions, such as a contract
   > upgrade offer."
2. Change **Contract** to *Two year* and **Payment Method** to *Credit card (automatic)*.
   > "If this customer moved to a two-year contract on automatic payment, the risk would drop from
   > {pa.churn_probability:.0%} to {whatif_p:.0%}, {whatif_label} risk." *(Then switch the two fields back.)*
3. Switch to *Profile B – loyal DSL customer*.
   > "A five-year customer on a two-year DSL contract gets {pshow(pb.churn_probability)}, {pb.risk_label} risk."
4. **Score a customer list.** Upload `app/sample_customers.csv`.
   > "The team can also upload a whole list. Customers are sorted by risk and the call list can
   > be downloaded. Below it, the value estimate compares whom to call. The cost, the share of
   > churners an offer keeps and the extra months are our assumptions, set with these inputs; the
   > probabilities come from the calibrated model."
5. **About the model.** Briefly show the metrics with confidence intervals.

## 6:15 – 7:00 · Drivers, recommendations, limits (Speaker 1, slides 10, 14–15)

> "SHAP shows the model relies most on {feats_txt}. Related attributes, like the monthly bill and
> the services it pays for, are shown together because the model cannot separate them. Our recommendations: use the High-risk
> list as the call list, focus offers on new month-to-month customers, test every offer with a
> control group, and retrain the model regularly. The limits: this is fictional sample data from one
> quarter, so the model classifies a snapshot rather than forecasting the future. Thank you."

---

**Checklist after recording:** audio clear, app text readable, no personal data on screen, video
uploaded with public (no-login) access and the link pasted into the report appendix and slide 16.
"""
out = ROOT / "docs" / "demo_video_script.md"
out.write_text(text, encoding="utf-8")
print("wrote", out)
