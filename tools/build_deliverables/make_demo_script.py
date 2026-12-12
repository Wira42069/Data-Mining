"""Write docs/demo_video_script.md from the pipeline outputs. Usage: python make_demo_script.py <project_root>

Reads whatif.json (written by make_whatif.py in the project environment) for the what-if example and the
value estimate, so this script itself needs only pandas.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
TAB = ROOT / "reports" / "tables"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


q = load(TAB / "data_quality.json")
fz = load(ROOT / "reports" / "frozen_criteria.json")
tr = load(ROOT / "reports" / "test_results.json")
wi = load(Path(__file__).with_name("whatif.json"))
gains = pd.read_csv(TAB / "test_gains.csv").set_index("top_share_contacted")
imp = pd.read_csv(TAB / "shap_group_importance.csv")
prof = pd.read_csv(TAB / "shap_example_profiles.csv")
sub_tests = pd.read_csv(TAB / "test_subgroup_tests.csv")
t = tr["test"]
pa = prof[prof.profile.str.startswith("Profile A")].iloc[0]
pb = prof[prof.profile.str.startswith("Profile B")].iloc[0]
cv = pd.read_csv(TAB / "cv_model_comparison.csv")
cv = cv[cv.variant.str.contains(" | ", regex=False)].sort_values("recall_at_floor_mean", ascending=False)


def vname(variant):
    model, strategy = variant.split(" | ")
    return f"{model} " + {"Original data": "on the original data", "SMOTENC": "with SMOTENC",
                          "Class weights": "with class weights"}[strategy]


sel = vname(tr["selected_variant"])
top = vname(tr["top_cv_variant"])
runner_up = cv[cv.model != tr["selected_variant"].split(" | ")[0]].iloc[0]
tie = not tr["top_beats_lr_by_margin"]
words = {"Tenure & total charges": "tenure", "Services": "the services a customer has",
         "Contract": "the contract type", "Partner & dependents": "whether they have a partner or dependents",
         "Payment method": "the payment method", "Paperless billing": "paperless billing"}
feats = [words.get(g, g.lower()) for g in imp.group.head(3)]
feats_txt = ", ".join(feats[:-1]) + " and " + feats[-1]
pr_tests = sub_tests[sub_tests.metric.isin(["precision", "recall"])]
no_gap = bool((pr_tests.p_value >= 0.05).all())
plans = {p["plan"]: p for p in wi["value_plans"]}
high = plans["High risk only (call list)"]
high_med = plans["High and Medium risk"]
everyone = plans["Everyone on the list"]


def pshow(p):
    return f"{p:.0%}" if p >= 0.01 else "under 1%"


def money(v):
    return f"{'minus ' if v < 0 else ''}${abs(v):,.0f}"


if tr["top_cv_variant"] == tr["selected_variant"]:
    selection = (f"""Out of 17 variants, the best was **{sel}**, catching {tr['cv_recall_at_floor_top']:.0%} of churners
> in cross-validation. The best complex model, {vname(runner_up.variant)}, reached {runner_up.recall_at_floor_mean:.0%}.
> So the simplest model to explain was also the best in this comparison, and the rule chose it directly.""")
elif tie:
    selection = (f"""Out of 17 variants the best was {top}, but it was only {tr['gain_top_vs_lr'] * 100:.1f} points ahead
> of plain Logistic Regression, inside the margin. By our rule that is a tie, so we chose the model that
> is easiest to explain: **{sel}**.""")
else:
    selection = (f"""Out of 17 variants the best was {top}. It beat plain Logistic Regression by more than the
> margin, so we selected **{sel}**.""")
rb_path = ROOT / "reports" / "robustness_results.json"
rb = json.loads(rb_path.read_text(encoding="utf-8")) if rb_path.exists() else None
if rb and tr["selected_variant"].startswith("Logistic Regression") and rb["nested_best_other_minus_lr"] > rb["margin"]:
    selection += (f"""
> A stricter check, nested cross-validation, put {rb['nested_best_other_model']} about {rb['nested_best_other_minus_lr'] * 100:.0f} points ahead,
> well within the spread between folds. So our model is a defensible choice, not a clear winner.""")
below_target = t["roc_auc"] < fz["roc_auc_target"]
target_note = (f""" Ranking quality was a bit lower than in cross-validation: ROC-AUC {t['roc_auc']:.3f}, just under the
> {fz['roc_auc_target']:.3f} target we set, though within the uncertainty of a test set this size.""" if below_target else
               f""" ROC-AUC was {t['roc_auc']:.3f}, above our {fz['roc_auc_target']:.3f} target.""")
fair = ("Precision and recall do not differ significantly between men and women, or between seniors and others."
        if no_gap else "Some groups differ in precision or recall, so the team should monitor them.")

text = f"""# Demo Video Script (about 7 minutes)

Narrated walkthrough for the demo-video component: about two and a half minutes of slides, then
four and a half minutes in the app. Every number below comes from the pipeline outputs
(`reports/test_results.json`, `reports/tables/`, `tools/build_deliverables/whatif.json`). Record at
1080p. Adjust timings to the length your lecturer requires.

**Before recording**

1. `streamlit run app/streamlit_app.py` and open <http://localhost:8501> (or use the deployed app);
   score one customer once so the model is cached.
2. Close notifications; zoom the browser to 110–125% so text is readable in the video.
3. Decide who speaks each part (suggested split for five speakers below).

---

## 0:00 – 0:30 · Problem (Speaker 1, slides 1–2)

> "Hi, we are Group [X]. Our client is the retention team of a telecom company. Last quarter
> {q['churned']:,} of {q['rows']:,} customers left, that is {q['churn_rate']:.1%}. The team cannot call
> everyone, so our question is: **who should they call first?**"

## 0:30 – 1:10 · Data and approach (Speaker 2, slides 3–4)

> "We used the IBM Telco Customer Churn sample data and followed the KDD process. We removed
> identifiers, location fields and four columns that leak the answer, such as the churn score.
> We also left out the monthly bill, because it is just the sum of the service prices, and gender
> and senior status, which added nothing measurable. That leaves {fz['n_features']} attributes. In the data,
> month-to-month customers and customers in their first months churn the most."

## 1:10 – 1:50 · How we judge and select models (Speaker 3, slides 5–7)

> "Accuracy would fool us: a model that says nobody leaves is {1 - q['churn_rate']:.0%} accurate. So we used
> the team's own rule: call from the top of the risk list while at least 7 in 10 calls reach a
> real churner, and catch as many churners as possible. That is **recall at 70% precision**.
> We froze this metric, a {tr['margin'] * 100:.0f}-point margin and the selection rule before tuning.
> {selection}"

## 1:50 – 2:30 · Results on unseen customers (Speaker 4, slides 8–9)

> "On {t['customers']:,} customers the model had never seen, it flagged {t['flagged']} as high risk.
> {t['true_positives']} of them really left, {t['precision_at_threshold']:.0%} precision, and they are
> {t['recall_at_threshold']:.0%} of all churners. If the team can only make a fixed number of calls, the
> riskiest 20% of customers contain {gains.loc[0.2, 'share_of_churners_reached']:.0%} of all churners,
> {gains.loc[0.2, 'lift']:.1f} times better than a random list.{target_note}"

## 2:30 – 6:30 · Live demo (Speaker 5, slide 12, then the browser)

1. **Score one customer.** Choose *Profile A – new fibre customer*.
   > "This customer is three months in, month-to-month, on fibre, paying by electronic check.
   > The model gives a {pa.churn_probability:.0%} churn probability, {pa.risk_label} risk. The chart under
   > 'Why this score?' shows the reasons: orange bars push the risk up, blue bars pull it down.
   > The model mainly looks at {feats_txt}. On the left, the suggestions turn these
   > reasons into actions, such as a contract upgrade offer. The probability is calibrated, so a
   > score like this means roughly that share of similar customers really leave."
2. Change **Contract** to *Two year* and **Payment Method** to *Credit card (automatic)*.
   > "If this customer moved to a two-year contract with automatic payment, the risk would drop
   > from {wi['before']:.0%} to {wi['after']:.0%}, {wi['after_label']} risk. That tells the team which offer to
   > make." *(Switch the two fields back.)*
3. Switch to *Profile B – loyal DSL customer*.
   > "A five-year customer on a two-year DSL contract gets {pshow(pb.churn_probability)}, {pb.risk_label} risk.
   > Notice there is no gender or age field: the model does not use them. We checked the flags
   > anyway: {fair[0].lower() + fair[1:]}"
4. **Score a customer list.** Open the tab and click *Load the example list (25 hypothetical customers)*.
   > "The team can also upload a whole list, as a CSV or Excel file. The app checks every column
   > and value, and if something is wrong it names the rows to fix instead of crashing. Customers
   > are sorted by risk, and the High-risk call list can be downloaded with one click."
5. Scroll to **Is calling these customers worth it?**
   > "This value estimate compares whom to call. The probabilities come from the model, but the
   > call cost, the offer cost and how many churners an offer keeps are assumptions the team
   > sets here. With our default assumptions on the test customers, per 1,000 customers, calling
   > the High-risk list is worth about {money(high['net_value_per_1000'])}, High and Medium {money(high_med['net_value_per_1000'])},
   > and everyone {money(everyone['net_value_per_1000'])}. These are illustrations, not results: with real costs
   > the best stopping point can change."
6. **About the model.** Briefly show the test metrics with their confidence intervals.
   > "The last tab is for anyone who wants to check our work: which model was selected and why,
   > the test results with their confidence intervals, and the comparison of all 17 variants.
   > The intervals are wide because the test set has only {t['churners']} churners, and we show them
   > on purpose."

## 6:30 – 7:00 · Recommendations and limits (Speaker 1, slides 14–15)

> "Our recommendations: start with the High-risk list as the call list, focus offers on new
> month-to-month customers, test every offer with a control group, and retrain when fewer than
> 7 in 10 calls reach a real churner. The limits: this is fictional data from one quarter, and we
> evaluated the same test set twice, before and after a code review. Thank you."

---

**Checklist after recording:** audio clear, app text readable, no personal data on screen, video
uploaded with public (no-login) access and the link pasted into the report appendix and slide 16.
"""
out = ROOT / "docs" / "demo_video_script.md"
out.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
spoken = " ".join(line[1:] for line in text.splitlines() if line.lstrip().startswith(">"))
n_words = len(re.findall(r"[A-Za-z0-9$%.,'-]+", spoken))
print("wrote", out, f"({n_words} spoken words)")
