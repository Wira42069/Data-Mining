"""Build the stakeholder presentation (PPTX) from the pipeline outputs. Usage: python build_slides.py <project_root>"""
import json
import sys
from pathlib import Path

import pandas as pd

from pptx_helpers import (AQUA, BLUE, GRAY, GREEN, HEAD, ICE, INK, LIGHT, MUTED, NAVY, ORANGE, WHITE,
                          Deck, H, W)

ROOT = Path(sys.argv[1])
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
ASSETS = ROOT / "deliverables" / "assets"

q = json.loads((TAB / "data_quality.json").read_text(encoding="utf-8"))
fz = json.loads((ROOT / "reports" / "frozen_criteria.json").read_text(encoding="utf-8"))
tr = json.loads((ROOT / "reports" / "test_results.json").read_text(encoding="utf-8"))
cv = pd.read_csv(TAB / "cv_model_comparison.csv")
gains = pd.read_csv(TAB / "test_gains.csv")
subgroups = pd.read_csv(TAB / "test_subgroups.csv")
subgroup_tests = pd.read_csv(TAB / "test_subgroup_tests.csv")
ablation = pd.read_csv(TAB / "sensitive_ablation_cv.csv")
shap_imp = pd.read_csv(TAB / "shap_group_importance.csv")
shap_seg = pd.read_csv(TAB / "shap_by_segment.csv")
churn_cat = pd.read_csv(TAB / "churn_rate_by_category.csv")
bands = pd.read_csv(TAB / "churn_by_tenure_band.csv")

t, ci = tr["test"], tr["test_ci95"]
floor = fz["precision_floor"]
MODEL_COLORS = {"Logistic Regression": BLUE, "Decision Tree": ORANGE, "Random Forest": AQUA,
                "SVM": ORANGE, "KNN": ORANGE, "XGBoost": GREEN}

D = Deck("Churn risk for retention support  ·  COMP6140001 Data Mining  ·  Group [X]")


def rate(feature, category):
    r = churn_cat[(churn_cat.feature == feature) & (churn_cat.category == category)]
    return float(r.churn_rate.iloc[0])


def friendly(feature, category):
    """'Contract', 'Month-to-month' -> 'month-to-month contract' (for slide text)."""
    c = str(category)
    if feature == "Contract":
        return f"{c.lower().replace('one year', 'one-year').replace('two year', 'two-year')} contract"
    if feature == "Internet Service":
        return {"Fiber optic": "fibre internet", "DSL": "DSL internet", "No": "no internet service"}.get(c, c)
    if feature == "Payment Method":
        return {"Electronic check": "electronic-check payment", "Mailed check": "mailed-check payment",
                "Bank transfer (automatic)": "automatic bank transfer",
                "Credit card (automatic)": "automatic card payment"}.get(c, c)
    if feature == "Senior Citizen":
        return "senior citizen" if c == "Yes" else "not a senior citizen"
    if feature == "Paperless Billing":
        return "paperless billing" if c == "Yes" else "paper billing"
    if feature in ("Partner", "Dependents"):
        noun = {"Partner": "a partner", "Dependents": "dependents"}[feature]
        return f"has {noun}" if c == "Yes" else f"no {noun.replace('a ', '')}"
    if feature == "Gender":
        return c.lower()
    if c == "No internet service":
        return "no internet service"
    if c == "No phone service":
        return "no phone service"
    return f"has {feature.lower()}" if c == "Yes" else f"no {feature.lower()}"


FEATURE_WORDS = {"Tenure Months": "tenure", "Monthly Charges": "monthly charges", "Total Charges": "total charges"}


def feature_word(f):
    return FEATURE_WORDS.get(f, f.lower())


def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


# Short names of the SHAP attribute groups (for slide titles and notes).
GROUP_SHORT = {"Tenure & total charges": "tenure", "Services": "services",
               "Contract": "contract type", "Partner & dependents": "family status",
               "Payment method": "payment method", "Paperless billing": "paperless billing"}


def segment_friendly(group, label):
    """Readable name of a SHAP customer segment, e.g. '0-6 months tenure'."""
    lab = str(label).replace("-", "–")
    if group == "Contract":
        return friendly("Contract", label)
    if group == "Tenure & total charges":
        return f"{lab} tenure"
    if group == "Services":
        return {"Fiber optic internet": "fibre internet", "no internet": "no internet service"}.get(lab, lab)
    if group == "Payment method":
        return friendly("Payment Method", label)
    if group == "Partner & dependents":
        return "has dependents" if lab == "has dependents" else "no dependents"
    return lab


# Strongest raising / lowering segment of each group, ranked across groups.
_up = shap_seg.loc[shap_seg.groupby("group").mean_shap.idxmax()]
_dn = shap_seg.loc[shap_seg.groupby("group").mean_shap.idxmin()]
shap_up = _up[_up.mean_shap >= 0.05].sort_values("mean_shap", ascending=False)
shap_down = _dn[_dn.mean_shap <= -0.05].sort_values("mean_shap")


# 1 ---------------------------------------------------------------- Title
s = D.slide(dark=True, notes=(
    "Good morning. We are presenting to the retention team. Our question is simple: which customers are about to "
    "leave, and who should the team call first? We used the IBM Telco sample data of a fictional telecom company "
    "and followed the full KDD process."))
D.circle(s, 0.75, 1.55, 0.5, ORANGE, name="Motif dot")
D.text(s, "Who will leave next?", 0.75, 2.3, 11.5, 1.1, size=48, bold=True, font=HEAD, color=WHITE)
D.text(s, "Predicting telecom customer churn to focus the retention budget", 0.75, 3.45, 11.5, 0.7,
       size=24, color=ICE)
D.text(s, [[("Final project  ·  COMP6140001 Data Mining  ·  BINUS University", {})],
           [("Group [X]: [Name 1], [Name 2], [Name 3], [Name 4], [Name 5]", {})],
           [("December 2026", {})]], 0.75, 5.2, 11.5, 1.2, size=16, color=ICE)

# 2 ---------------------------------------------------------------- Problem
s = D.slide("One in four customers left this quarter", notes=(
    f"In the quarter we analysed, {q['churned']:,} of {q['rows']:,} customers left: {q['churn_rate']:.1%}. Winning a "
    "new customer costs five to 25 times more than keeping one, according to studies summarised in Harvard Business "
    "Review. But the team cannot call everyone. Every call to a customer who would have stayed is a wasted offer; "
    "every churner we miss is lost revenue. So the question is who to call first."))
D.rect(s, 0.6, 1.6, 4.3, 4.9, LIGHT, rounded=True, name="Stat card")
D.text(s, f"{q['churn_rate']:.1%}", 0.9, 1.95, 3.8, 1.3, size=66, bold=True, color=ORANGE, font=HEAD)
D.text(s, f"of customers churned\n({q['churned']:,} of {q['rows']:,})", 0.9, 3.3, 3.8, 0.9, size=18, color=GRAY)
D.text(s, "5–25×", 0.9, 4.45, 3.8, 0.9, size=40, bold=True, color=NAVY, font=HEAD)
D.text(s, "cost of winning a new customer vs keeping one (Gallo, 2014)", 0.9, 5.3, 3.8, 0.9, size=14, color=GRAY)
D.text(s, "The retention team has a limited budget. Two kinds of mistakes cost money:", 5.4, 1.6, 7.3, 0.8,
       size=18, color=INK)
for i, (head, body, col) in enumerate([
        ("Missed churner", "A customer leaves without being contacted: lost recurring revenue.", ORANGE),
        ("Wasted offer", "A customer who would have stayed gets a call and a discount: wasted budget.", BLUE)]):
    y = 2.55 + i * 1.55
    D.rect(s, 5.4, y, 7.3, 1.3, LIGHT, rounded=True)
    D.circle(s, 5.65, y + 0.38, 0.55, col, label=str(i + 1), size=16)
    D.text(s, head, 6.45, y + 0.2, 6.0, 0.45, size=18, bold=True, color=INK)
    D.text(s, body, 6.45, y + 0.65, 6.0, 0.55, size=15, color=GRAY)
D.text(s, [[("Our question: ", {"bold": True, "color": NAVY}),
            ("which customers should the team contact first, so most calls reach real churners?", {})]],
       5.4, 5.75, 7.3, 0.8, size=17)

# 3 ---------------------------------------------------------------- Approach
s = D.slide("We followed the KDD process from raw data to a demo", notes=(
    "We followed the five KDD stages. Selection: the IBM file, minus identifiers and four columns that leak the answer. "
    "We also left out the monthly bill, which is just the sum of the service prices, and gender and senior status, "
    "which added nothing measurable. Preprocessing: fixing 11 blank charges and splitting off a test set. "
    "Transformation: scaling and encoding inside the pipeline. Data mining: six models times three imbalance "
    "strategies, 17 variants. Evaluation and interpretation: a selection rule frozen in advance, calibration, SHAP "
    "and the demo."))
D.picture(s, ASSETS / "kdd_workflow.png", 0.6, 1.55, 12.1, 3.6)
for i, (big, small) in enumerate([(f"{q['rows']:,}", f"customers, {fz['n_features']} attributes used"),
                                  ("4", "leakage columns removed"),
                                  ("17", "model variants compared"),
                                  ("0", "gender or age inputs to the model")]):
    x = 0.6 + i * 3.1
    D.rect(s, x, 5.35, 2.85, 1.35, LIGHT, rounded=True)
    D.text(s, big, x + 0.25, 5.42, 2.4, 0.7, size=30, bold=True, color=NAVY, font=HEAD)
    D.text(s, small, x + 0.25, 6.07, 2.5, 0.5, size=13, color=GRAY)

# 4 ---------------------------------------------------------------- EDA
s = D.slide("Short contracts and new customers churn the most", notes=(
    f"Before modelling we explored the data. Month-to-month customers churn at {rate('Contract','Month-to-month'):.0%}, "
    f"two-year customers at {rate('Contract','Two year'):.0%}. Churn is concentrated in the first year. Fibre customers, "
    "people paying by electronic check and customers without tech support also churn far more often. These patterns "
    "guided our expectations, but the models learn them from the data themselves."))
cats = ["Month-to-month", "One year", "Two year"]
D.bar_chart(s, cats, [rate("Contract", c) for c in cats], 0.6, 1.55, 6.0, 2.6,
            colors=[ORANGE, BLUE, BLUE], title="Churn rate by contract", max_val=0.6, font_size=13)
first_year = float(bands[bands.columns[1]].iloc[0])
band_labels = bands.iloc[:, 0].astype(str).tolist()
D.bar_chart(s, [f"{b} mo" for b in band_labels], bands["mean"].tolist(), 0.6, 4.25, 6.0, 2.6,
            colors=[ORANGE] + [BLUE] * (len(band_labels) - 1), title="Churn rate by tenure", horizontal=False,
            max_val=0.6, font_size=13)
facts = [
    ("Fibre internet", f"{rate('Internet Service','Fiber optic'):.0%} churn vs {rate('Internet Service','DSL'):.0%} on DSL"),
    ("Electronic check", f"{rate('Payment Method','Electronic check'):.0%} churn vs {rate('Payment Method','Credit card (automatic)'):.0%} on auto-pay card"),
    ("No tech support", f"{rate('Tech Support','No'):.0%} churn vs {rate('Tech Support','Yes'):.0%} with support"),
    ("No online security", f"{rate('Online Security','No'):.0%} churn vs {rate('Online Security','Yes'):.0%} with it"),
]
for i, (head, body) in enumerate(facts):
    y = 1.6 + i * 1.3
    D.rect(s, 7.1, y, 5.6, 1.1, LIGHT, rounded=True)
    D.circle(s, 7.3, y + 0.3, 0.5, ORANGE)
    D.text(s, head, 8.05, y + 0.12, 4.5, 0.4, size=17, bold=True)
    D.text(s, body, 8.05, y + 0.55, 4.5, 0.45, size=15, color=GRAY)

# 5 ---------------------------------------------------------------- Metric
lazy = 1 - q["churn_rate"]
s = D.slide("We judge models the way the retention team works", notes=(
    f"Accuracy would fool us: a lazy model that says nobody leaves is right {lazy:.1%} of the time and catches nobody. "
    f"Instead we use recall at a {floor:.0%} precision floor. Rank customers by risk, call from the top, and stop before "
    "fewer than 7 in 10 calls reach a real churner. The best model is the one that reaches the most churners under "
    "that rule. We froze this floor, the minimum improvement margin and the selection rule before tuning any model."))
D.rect(s, 0.6, 1.6, 5.7, 4.9, NAVY, rounded=True)
D.text(s, "Our rule", 0.95, 1.85, 5.0, 0.5, size=18, bold=True, color=ICE)
D.text(s, f"At least 7 in 10", 0.95, 2.35, 5.2, 1.0, size=44, bold=True, color=WHITE, font=HEAD)
D.text(s, "customers we call should really be about to leave (precision ≥ 70%).", 0.95, 3.35, 5.0, 0.9,
       size=17, color=ICE)
D.text(s, "Then catch as many churners as possible.", 0.95, 4.35, 5.0, 0.5, size=17, bold=True, color=WHITE)
D.text(s, "Main metric: recall at 70% precision", 0.95, 5.6, 5.0, 0.5, size=15, color=ICE)
D.text(s, "Why not accuracy?", 6.8, 1.6, 5.9, 0.5, size=20, bold=True, color=NAVY)
D.text(s, [[("A model that says ", {}), ("“nobody leaves”", {"bold": True}),
            (f" is {lazy:.1%} accurate, yet it catches zero churners.", {})]], 6.8, 2.15, 5.9, 0.9, size=16)
D.text(s, "Also reported", 6.8, 3.25, 5.9, 0.5, size=20, bold=True, color=NAVY)
D.bullets(s, [
    "PR-AUC and ROC-AUC: ranking quality over all thresholds",
    "Precision, recall and F1 at the default threshold",
    "Mean ± SD over the same five folds for every model",
    "95% bootstrap intervals on the held-out test set",
], 6.8, 3.8, 5.9, 2.4, size=16)

# 6 ---------------------------------------------------------------- Comparison
tuned = cv[cv["model"].isin(MODEL_COLORS)].copy()
best = tuned.sort_values("recall_at_floor_mean", ascending=False).groupby("model").head(1)
best = best.sort_values("recall_at_floor_mean", ascending=False)
s = D.slide("Six models, three imbalance strategies, one fair test", notes=(
    "We tuned 17 model variants on exactly the same five folds and scored them the same way. The chart shows the best "
    f"variant of each model on our main metric. The dummy model catches nobody at 70% precision. Plain Logistic "
    f"Regression catches {fz['lr_benchmark_recall_at_floor_cv_mean']:.0%}. Fold-to-fold variation is about "
    f"±{fz['lr_benchmark_recall_at_floor_cv_std'] * 100:.0f} points, so small gaps are noise."))
labels = [f"{m}  ({v.split(' | ')[1]})" for m, v in zip(best["model"], best["variant"])]
D.bar_chart(s, labels + ["Dummy baseline"], best["recall_at_floor_mean"].tolist() + [0.0],
            0.6, 1.55, 7.4, 5.1, colors=[NAVY if i == 0 else BLUE for i in range(len(labels))] + [MUTED],
            title="Recall at 70% precision (5-fold CV mean, best variant per model)", max_val=0.7, font_size=13)
piv = tuned.pivot(index="model", columns="strategy_key", values="recall_at_floor_mean")
smote_lower = int((piv["smote"] < piv["none"]).sum())
model_best = tuned.groupby("model")["recall_at_floor_mean"].max().sort_values(ascending=False)
top_spread = model_best.iloc[0] - model_best.iloc[min(3, len(model_best) - 1)]
D.rect(s, 8.4, 1.6, 4.3, 5.0, LIGHT, rounded=True)
D.text(s, "What we learned", 8.7, 1.8, 3.8, 0.5, size=19, bold=True, color=NAVY)
D.bullets(s, [
    f"The best four models are only {top_spread * 100:.0f} point{'' if round(top_spread * 100) == 1 else 's'} apart; "
    "folds vary by about "
    f"±{fz['lr_benchmark_recall_at_floor_cv_std'] * 100:.0f} points.",
    (f"SMOTENC lowered the score for {smote_lower} of 6 models: rebalancing did not improve the ranking."
     if smote_lower >= 3 else
     f"SMOTENC helped {6 - smote_lower} of 6 models, mostly the weaker ones; the best models need no rebalancing."),
    f"{model_best.index[-1]} is clearly the weakest model.",
    "The dummy model never reaches 70% precision.",
], 8.7, 2.4, 3.8, 4.0, size=15)

# 7 ---------------------------------------------------------------- Selection
rb_path = ROOT / "reports" / "robustness_results.json"
rb = json.loads(rb_path.read_text(encoding="utf-8")) if rb_path.exists() else None
if rb is None:
    robust_note = ""
elif rb["nested_best_other_minus_lr"] > rb["margin"]:
    robust_note = (f" A later check, nested cross-validation, never tunes on the fold it scores. It put "
                   f"{rb['nested_best_other_model']} {rb['nested_best_other_minus_lr'] * 100:.1f} points ahead of "
                   "Logistic Regression: slightly over the margin, but well within the spread between folds. So "
                   "Logistic Regression is a defensible choice, not a clear winner.")
else:
    robust_note = " Nested cross-validation, which never tunes on the fold it scores, gave the same picture."
sel = tr["selected_variant"]
top = tr["top_cv_variant"]
tie = not tr["top_beats_lr_by_margin"]
nested_lead = rb is not None and sel.startswith("Logistic Regression") and     rb["nested_best_other_minus_lr"] > rb["margin"]
if sel != top:
    sel_title = "A tie at the top, so the simplest model wins"
elif sel.startswith("Logistic Regression"):
    sel_title = ("The simplest model tops the comparison, by a small margin" if nested_lead else
                 "The simplest model is also the best one")
else:
    sel_title = f"{sel.split(' | ')[0]} is the best model on our rule"
_tuned = tuned.sort_values("recall_at_floor_mean", ascending=False)
runner = _tuned[_tuned.model != sel.split(" | ")[0]].iloc[0]
gap_runner = (tr["cv_recall_at_floor_top"] - runner.recall_at_floor_mean) * 100
if sel == top:
    sel_story = (f"The top variant was {top.replace(' | ', ' with ')} itself. The best other model, "
                 f"{runner.variant.replace(' | ', ' with ')}, was {gap_runner:.1f} points behind, so the simplest model "
                 "to explain was also the best and the rule chose it directly.")
elif tie:
    sel_story = (f"The top variant was {top.replace(' | ', ' with ')}, {tr['gain_top_vs_lr'] * 100:+.1f} points over "
                 f"plain Logistic Regression. That is within the margin, so we chose {sel.replace(' | ', ' with ')}: as "
                 "good, and far easier to explain.")
else:
    sel_story = (f"The top variant was {top.replace(' | ', ' with ')}, {tr['gain_top_vs_lr'] * 100:+.1f} points over "
                 f"plain Logistic Regression. That beats the margin, so we chose {sel.replace(' | ', ' with ')}.")
s = D.slide(sel_title, notes=(
    f"Our rule was frozen before tuning: keep models that reach the AUC targets, take the top score, treat anything "
    f"within {tr['margin'] * 100:.0f} points as a tie, and pick the easiest to explain. " + sel_story + robust_note))
top5 = tuned.sort_values("recall_at_floor_mean", ascending=False).head(6)
rows = [[r.variant, f"{r.recall_at_floor_mean:.1%} ± {r.recall_at_floor_std:.1%}", f"{r.pr_auc_mean:.3f}",
         f"{r.roc_auc_mean:.3f}"] for r in top5.itertuples()]
lr_row = cv[cv.variant == "Logistic Regression benchmark"].iloc[0]
rows.append(["Plain LR benchmark (untuned)", f"{lr_row.recall_at_floor_mean:.1%} ± {lr_row.recall_at_floor_std:.1%}",
             f"{lr_row.pr_auc_mean:.3f}", f"{lr_row.roc_auc_mean:.3f}"])
hl = [i for i, r in enumerate(top5.itertuples()) if r.variant == sel]
D.table(s, ["Variant (top 6 by CV)", "Recall @70% P", "PR-AUC", "ROC-AUC"], rows, 0.6, 1.6, 7.9,
        [3.9, 1.6, 1.2, 1.2], font_size=13, row_h=0.5, highlight_rows=hl)
D.rect(s, 8.9, 1.6, 3.8, 4.9, NAVY, rounded=True)
D.text(s, "Selected model", 9.2, 1.85, 3.3, 0.45, size=16, color=ICE)
D.text(s, sel.replace(" | ", "\n"), 9.2, 2.3, 3.3, 1.2, size=24, bold=True, color=WHITE, font=HEAD)
if sel == top:
    box = [[("Best other model: ", {}), (runner.model, {"bold": True, "color": WHITE})],
           [("Behind by: ", {}), (f"{gap_runner:.1f} pts", {"bold": True, "color": WHITE}),
            (f" (margin {tr['margin'] * 100:.0f} pts)", {})],
           [("→ top score and easiest to explain", {"bold": True, "color": WHITE})]]
    if nested_lead:
        box += [[("", {})], [("Nested-CV check: ", {}), (f"{rb['nested_best_other_model']} "
                 f"+{rb['nested_best_other_minus_lr'] * 100:.1f} pts", {"bold": True, "color": WHITE})],
                [("→ defensible, not a clear winner", {"bold": True, "color": WHITE})]]
else:
    box = [[("Gain of the top variant over plain LR: ", {}),
            (f"{tr['gain_top_vs_lr'] * 100:+.1f} pts", {"bold": True, "color": WHITE})],
           [("Margin frozen in advance: ", {}), (f"{tr['margin'] * 100:.0f} pts", {"bold": True, "color": WHITE})],
           [("→ a tie, so the more explainable model wins" if tie else "→ a win beyond the margin",
             {"bold": True, "color": WHITE})]]
D.text(s, box, 9.2, 3.7, 3.3, 2.6, size=15, color=ICE, line_spacing=1.15)

# 8 ---------------------------------------------------------------- Test results
hits = round(t["precision_at_threshold"] * 10)
prec_note = ("right on our floor" if abs(t["precision_at_threshold"] - floor) <= 0.03 else
             "above our floor" if t["precision_at_threshold"] > floor else "a little below our floor")
s = D.slide(f"On unseen customers, {t['precision_at_threshold']:.0%} of those flagged really churned", notes=(
    f"We then scored the {t['customers']:,} held-out test customers. The model flags {t['flagged']} of them as high "
    f"risk. {t['true_positives']} of those really left: precision {t['precision_at_threshold']:.0%}, {prec_note}. "
    f"They are {t['recall_at_threshold']:.0%} of all {t['churners']} churners in the test set. The bootstrap interval "
    f"shows the uncertainty: with only {t['churners']} churners in the test set, recall could reasonably be several "
    f"points higher or lower. With the best possible cut-off on these customers, recall at 70% precision would be "
    f"{t['recall_at_floor']:.0%}; our threshold was fixed on training data, so we report both. " +
    (f"Ranking quality, at the bottom, is a little below cross-validation: ROC-AUC {t['roc_auc']:.3f} against our "
     f"{fz['roc_auc_target']:.3f} target, within the uncertainty." if t["roc_auc"] < fz["roc_auc_target"] else
     "Ranking quality is solid: ROC-AUC and PR-AUC are shown at the bottom.")))
stats = [
    (f"{t['precision_at_threshold']:.0%}", "of flagged customers really churned (precision)",
     f"95% CI {ci['precision_at_threshold'][0]:.0%}–{ci['precision_at_threshold'][1]:.0%}"),
    (f"{t['recall_at_threshold']:.0%}", f"of all {t['churners']} churners were flagged (recall)",
     f"95% CI {ci['recall_at_threshold'][0]:.0%}–{ci['recall_at_threshold'][1]:.0%}"),
    (f"{t['flagged']}", f"customers on the call list out of {t['customers']:,}",
     f"{t['flagged'] / t['customers']:.0%} of the customer base"),
]
for i, (big, label, sub) in enumerate(stats):
    y = 1.6 + i * 1.62
    D.rect(s, 0.6, y, 5.6, 1.42, LIGHT, rounded=True)
    D.text(s, big, 0.85, y + 0.12, 1.9, 1.0, size=40, bold=True, color=ORANGE if i < 2 else NAVY, font=HEAD,
           anchor="middle")
    D.text(s, label, 2.75, y + 0.2, 3.3, 0.7, size=15, color=INK)
    D.text(s, sub, 2.75, y + 0.88, 3.3, 0.4, size=12, color=GRAY)
D.picture(s, FIG / "test_confusion_matrix.png", 6.6, 1.5, 6.1, 4.3)
D.text(s, [[(f"Best possible recall at ≥{floor:.0%} precision on the test set: ", {}),
            (f"{t['recall_at_floor']:.0%}", {"bold": True, "color": NAVY}),
            (f"  (threshold above fixed on training data)", {})],
           [(f"ROC-AUC {t['roc_auc']:.3f} (95% CI {ci['roc_auc'][0]:.3f}–{ci['roc_auc'][1]:.3f})   ·   "
             f"PR-AUC {t['pr_auc']:.3f} (95% CI {ci['pr_auc'][0]:.3f}–{ci['pr_auc'][1]:.3f})", {})]],
       6.6, 5.85, 6.1, 0.8, size=12, color=GRAY, align="center")

# 9 ---------------------------------------------------------------- Gains
g = gains.set_index("top_share_contacted")
s = D.slide(f"Calling the riskiest 20% reaches {g.loc[0.2, 'share_of_churners_reached']:.0%} of all churners", notes=(
    f"If the team can only make a fixed number of calls, the ranking matters most. Calling the riskiest 10% of "
    f"customers reaches {g.loc[0.1, 'share_of_churners_reached']:.0%} of all churners; the riskiest 20% reaches "
    f"{g.loc[0.2, 'share_of_churners_reached']:.0%}, and 30% reaches {g.loc[0.3, 'share_of_churners_reached']:.0%}. "
    "A random call list would reach only 10, 20 and 30 percent. So if the budget is a fixed number of calls, "
    "work down the ranked list until the budget runs out."))
xs = [0] + g.index.tolist() + [1.0]
ys = [0] + g["share_of_churners_reached"].tolist() + [1.0]
D.line_xy(s, [("Our model (test set)", xs, ys, NAVY, False), ("Random call list", [0, 1], [0, 1], MUTED, True)],
          0.6, 1.5, 7.2, 5.2, "Share of customers contacted (riskiest first)", "Share of all churners reached")
for i, share in enumerate([0.1, 0.2, 0.3]):
    y = 1.6 + i * 1.62
    D.rect(s, 8.3, y, 4.4, 1.42, LIGHT, rounded=True)
    D.text(s, f"Top {share:.0%}", 8.55, y + 0.15, 1.9, 0.5, size=18, bold=True, color=NAVY)
    D.text(s, f"{g.loc[share, 'share_of_churners_reached']:.0%}", 10.5, y + 0.1, 2.0, 0.8, size=36, bold=True,
           color=ORANGE, font=HEAD, align="right")
    D.text(s, f"{int(g.loc[share, 'customers_contacted'])} calls reach {int(g.loc[share, 'churners_reached'])} churners "
              f"({g.loc[share, 'lift']:.1f}× random)", 8.55, y + 0.88, 4.0, 0.45, size=13, color=GRAY)

# 10 --------------------------------------------------------------- SHAP global
top_groups = shap_imp.head(4)
title3 = join(GROUP_SHORT[g] for g in top_groups.group.head(3))
s = D.slide(f"{title3[0].upper() + title3[1:]} drive the risk score", notes=(
    "SHAP splits each prediction into contributions from each attribute. Total charges grow with tenure, so the "
    "model cannot separate them, and we show related attributes together as groups. Averaged over the test "
    f"customers, the model relies most on {join(GROUP_SHORT[g] for g in top_groups.group)}: together "
    f"{top_groups.share_of_total.sum():.0%} of the explanation. "
    "Remember that SHAP shows what the model uses, not proof of cause. Still, it matches what we saw in the data and "
    "gives the team concrete levers."))
D.picture(s, FIG / "shap_importance.png", 0.5, 1.6, 7.5, 4.9)
D.rect(s, 8.3, 1.6, 4.4, 5.0, LIGHT, rounded=True)
D.text(s, "How to read it", 8.6, 1.8, 3.9, 0.5, size=19, bold=True, color=NAVY)
D.bullets(s, [
    "Longer bars: the group moves risk scores more.",
    "Push risk up: " + join(segment_friendly(r.group, r.label) for r in shap_up.head(3).itertuples()) + ".",
    "Pull risk down: " + join(segment_friendly(r.group, r.label) for r in shap_down.head(3).itertuples()) + ".",
    "Related attributes are grouped: tenure with total charges, all services together.",
    "Correlation, not causation: test actions with an experiment.",
], 8.6, 2.4, 3.9, 4.2, size=15)

# 11 --------------------------------------------------------------- SHAP local
prof = pd.read_csv(TAB / "shap_example_profiles.csv")
pa_p = prof[prof.profile.str.startswith("Profile A")].churn_probability.iloc[0]
s = D.slide("Every score comes with its reasons", notes=(
    "Here are two made-up customers. Profile A is three months in, on a month-to-month fibre plan, paying by "
    f"electronic check: about {pa_p:.0%} risk, and the bars show why: short tenure, the monthly contract and the "
    "payment method. Profile B has been with us five years on a two-year DSL contract with automatic payment and a "
    "family: under one percent. The reasons point straight to an action, such as offering a contract upgrade or "
    "switching to automatic payment."))
D.picture(s, FIG / "shap_example_profiles.png", 0.4, 1.35, 7.7, 5.6)
D.rect(s, 8.3, 1.6, 4.4, 5.0, LIGHT, rounded=True)
D.text(s, "What the team does", 8.6, 1.8, 3.9, 0.5, size=19, bold=True, color=NAVY)
D.text(s, [[("Profile A", {"bold": True, "color": ORANGE})],
           [("Offer a 1–2 year contract incentive, an onboarding call and a switch to automatic payment.", {})],
           [("", {})],
           [("Profile B", {"bold": True, "color": BLUE})],
           [("No action needed; keep in the regular programme.", {})],
           [("", {})],
           [("Orange bars raise the risk, blue bars lower it.", {"color": GRAY})]],
       8.6, 2.4, 3.9, 4.0, size=15)

# 12 --------------------------------------------------------------- Demo
wi_path = Path(__file__).with_name("whatif.json")
wi = json.loads(wi_path.read_text(encoding="utf-8")) if wi_path.exists() else None
value_note = ""
if wi and wi.get("value_plans"):
    vp = {v["plan"]: v["net_value_per_1000"] for v in wi["value_plans"]}
    def usd(v):
        return f"{'minus ' if v < 0 else ''}${abs(v):,.0f}"
    value_note = (f" With our illustrative default assumptions, per 1,000 customers, calling the High-risk list is "
                  f"worth about {usd(vp['High risk only (call list)'])}, High and Medium "
                  f"{usd(vp['High and Medium risk'])}, and everyone {usd(vp['Everyone on the list'])}. The team should "
                  "enter its own costs before choosing where to stop.")
s = D.slide("Demo: the Churn Risk Assistant", notes=(
    "The demo is a Streamlit app. The team enters a customer's contract, tenure, services and billing, and gets a calibrated "
    "churn probability, a High, Medium or Low label, the factors behind it and suggested actions. A second tab scores "
    "a whole customer list from a CSV file, checks the file and names any rows to fix, exports the call list, and "
    "estimates whether calling is worth it from the calibrated probabilities and the team's own cost assumptions."
    + value_note + " A third tab shows how the model was evaluated. The app is online; the link is on the last "
    "slide. [Switch to the live demo here.]"))
app_img = ASSETS / "app_profile_a.png"
if app_img.exists():
    D.picture(s, app_img, 0.45, 1.45, 8.7, 4.1)
if wi:
    D.rect(s, 0.45, 5.7, 8.7, 0.95, LIGHT, rounded=True)
    D.text(s, [[("What-if  ", {"bold": True, "color": NAVY}),
                ("Same customer on a two-year contract with automatic card payment: ", {}),
                (f"{wi['before']:.0%} → {wi['after']:.0%} ({wi['after_label']} risk)", {"bold": True, "color": ORANGE})]],
           0.7, 5.78, 8.3, 0.8, size=15, anchor="middle")
D.rect(s, 9.4, 1.6, 3.3, 5.05, LIGHT, rounded=True)
D.text(s, "What it does", 9.6, 1.8, 2.95, 0.5, size=19, bold=True, color=NAVY)
D.bullets(s, [
    "Input: contract, tenure, services, billing; no gender or age",
    "Output: churn probability and High / Medium / Low label",
    "Top factors that raise or lower the risk",
    "Suggested retention actions",
    "Batch scoring of a CSV customer list",
    "Value estimate with six adjustable assumptions",
], 9.6, 2.4, 2.95, 4.1, size=14)

# 13 --------------------------------------------------------------- Fairness
pr_tests = subgroup_tests[subgroup_tests.metric.isin(["precision", "recall"])]
no_gap = bool((pr_tests.p_value >= 0.05).all())
fair_title = ("No significant accuracy gap by gender or senior status" if no_gap else
              "Accuracy differs by group, so we monitor it")
_abl = ablation.set_index("setting")["paired_diff_vs_final_mean"].iloc[1:]
adds_nothing = bool((_abl < tr["margin"]).all())
s = D.slide(fair_title, notes=(
    "The model does not use gender or senior status at all, but it could still treat groups differently through "
    "related attributes. So we checked precision and recall per group on the test set, with significance tests. "
    "Seniors are flagged more often because they churn more often, which is expected. " +
    ("Precision and recall do not differ significantly for either attribute. " if no_gap else
     "Some precision or recall differences are significant, so the team should monitor them. ") +
    ("And adding the attributes back would not improve the model by our margin, so leaving them out costs nothing."
     if adds_nothing else "Adding them back would raise recall somewhat; we accept that cost to avoid "
     "using gender and age.")))
rows = []
for r in subgroups.itertuples():
    rows.append([f"{r.attribute}: {r.group}", f"{r.customers}", f"{r.churn_rate:.0%}", f"{r.flag_rate:.0%}",
                 f"{r.precision_at_threshold:.0%}", f"{r.recall_at_threshold:.0%}"])
D.table(s, ["Test-set group", "Customers", "Churn rate", "Flagged", "Precision", "Recall"], rows, 0.6, 1.6, 8.2,
        [2.6, 1.2, 1.1, 1.1, 1.1, 1.1], font_size=13, row_h=0.5)
pmin = pr_tests.p_value.min()
D.text(s, f"Two-proportion z-tests: smallest p-value for precision or recall = {pmin:.2f}"
          + (" (no significant gap)" if no_gap else ""), 0.6, 4.75, 8.2, 0.4, size=13, color=GRAY)
ab = ablation.set_index("setting")
D.rect(s, 9.2, 1.6, 3.5, 5.0, LIGHT, rounded=True)
D.text(s, "Add them back?", 9.45, 1.8, 3.1, 0.5, size=18, bold=True, color=NAVY)
abl_lines = []
for i, label in enumerate(ab.index):
    diff = "" if i == 0 else f"  ({ab.loc[label, 'paired_diff_vs_final_mean'] * 100:+.1f} pts)"
    abl_lines.append([(label, {"bold": True, "size": 13, "space_after": 0})])
    abl_lines.append([(f"recall @70% P {ab.loc[label, 'recall_at_floor_mean']:.1%}{diff}", {"size": 13, "color": GRAY})])
D.text(s, abl_lines, 9.45, 2.4, 3.1, 4.1, size=13, line_spacing=1.1)

# 14 --------------------------------------------------------------- Recommendations
s = D.slide("What we recommend to the retention team", notes=(
    "Four recommendations. One, start with the High-risk list as the call list, and extend it to Medium risk only "
    "if the team's real costs show it pays. Two, lead with the levers the model "
    "points to: contract upgrades for new month-to-month customers, tech support and security bundles for fibre "
    "customers, and automatic payment. Three, test every offer with a control group so we learn what actually reduces "
    "churn. Four, retrain every quarter, and retrain sooner if fewer than 7 in 10 called customers turn out to be "
    "real churners."))
recs = [
    ("Start with the High-risk list", f"About {t['flagged'] / t['customers']:.0%} of customers; about "
                                     f"{t['precision_at_threshold']:.0%} are real churners. Extend once real costs "
                                     "are known."),
    ("Use the levers SHAP shows", "Contract upgrades for new month-to-month customers, support bundles for fibre, auto-pay."),
    ("Test offers with a control group", "SHAP is not causal. A/B tests show which offer actually keeps customers."),
    ("Retrain and monitor quarterly", "Trigger: call-list precision below 70% (checked against the control group). "
                                      "Also track precision per customer group."),
]
for i, (head, body) in enumerate(recs):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 1.6 + row * 2.55
    D.rect(s, x, y, 5.95, 2.3, LIGHT, rounded=True)
    D.circle(s, x + 0.3, y + 0.3, 0.6, ORANGE, label=str(i + 1), size=18)
    D.text(s, head, x + 1.1, y + 0.32, 4.6, 0.6, size=20, bold=True, color=NAVY)
    D.text(s, body, x + 1.1, y + 0.95, 4.6, 1.2, size=16, color=GRAY)

# 15 --------------------------------------------------------------- Limits & next steps
s = D.slide("Limits of this study and next steps", notes=(
    "Be clear about the limits. The data is a fictional sample: one company, one region, one quarter, and no timeline. "
    "The model classifies customers in this snapshot; it does not forecast next quarter. Money is not part of the model; "
    "the demo's value estimate uses assumptions the team sets. We also re-ran the whole pipeline after a code review "
    "and evaluated the same test set again, which we state openly. " +
    ("On the test set the ROC-AUC and PR-AUC came in below the targets we had set from cross-validation; the "
     "ROC-AUC gap is within the test set's sampling error, but we do not claim the targets were met. "
     if round(t["roc_auc"], 3) < tr["roc_auc_target"] or round(t["pr_auc"], 3) < tr["pr_auc_target"] else "") +
    "Next "
    "steps would be real data with dates, actual offer costs and customer value, and an experiment to measure the "
    "effect of retention offers."))
D.text(s, "Limits", 0.6, 1.6, 5.8, 0.5, size=20, bold=True, color=NAVY)
D.bullets(s, [
    "Fictional IBM sample data: one company, one region, one quarter",
    "Snapshot without dates: classifies this quarter, does not forecast the next",
    "No real costs: the 70% floor stands in for budget; the demo's value estimate uses assumed costs",
    f"Small test set ({t['churners']} churners): wide confidence intervals",
    "The test set was used for both pipeline versions",
] + ([f"Test ROC-AUC {t['roc_auc']:.3f} and PR-AUC {t['pr_auc']:.3f} fell below the CV-based targets"]
     if round(t["roc_auc"], 3) < tr["roc_auc_target"] or round(t["pr_auc"], 3) < tr["pr_auc_target"] else []) + [
], 0.6, 2.2, 5.8, 4.2, size=16)
D.text(s, "Next steps", 6.9, 1.6, 5.8, 0.5, size=20, bold=True, color=NAVY)
D.bullets(s, [
    "Real customer data with time stamps, usage, complaints and satisfaction",
    "Cost-sensitive threshold using real offer costs and customer value",
    "Uplift modelling: who is persuadable, not just who is at risk",
    "A fresh test sample (next quarter) and newer models such as TabPFN",
], 6.9, 2.2, 5.8, 4.2, size=16)

# 16 --------------------------------------------------------------- Close
s = D.slide(dark=True, notes="Thank you. We are happy to take questions, and we can show the demo live.")
D.circle(s, 0.75, 1.55, 0.5, ORANGE)
D.text(s, "Thank you", 0.75, 2.3, 11.5, 1.0, size=48, bold=True, font=HEAD, color=WHITE)
D.text(s, "Questions, and a live demo on request", 0.75, 3.35, 11.5, 0.6, size=22, color=ICE)
D.text(s, [[("Slides: ", {"bold": True, "color": WHITE}), ("[paste public link]", {})],
           [("Dataset: ", {"bold": True, "color": WHITE}),
            ("kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset", {})],
           [("Source code: ", {"bold": True, "color": WHITE}), ("github.com/Wira42069/Data-Mining", {})],
           [("Live demo: ", {"bold": True, "color": WHITE}), ("data-mining-5nwk32brrcqkszgktqe3ww.streamlit.app", {})],
           [("Demo video: ", {"bold": True, "color": WHITE}), ("[paste public link]", {})]],
       0.75, 4.4, 11.5, 2.4, size=16, color=ICE, line_spacing=1.2)

out = ROOT / "deliverables" / "Churn_Retention_Slides.pptx"
D.save(out)
print("saved", out, D.n, "slides")
