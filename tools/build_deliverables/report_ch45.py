"""
Executive summary, Chapter 4 (Implementation and Evaluation) and Chapter 5 (Conclusion and Suggestions).

All numbers come from the pipeline outputs in ctx. Figure and table numbers are written as
{fig:key} / {tab:key} tokens and resolved by Report.save(), so forward references work.
"""
import re

import pandas as pd

APP_URL = "https://data-mining-5nwk32brrcqkszgktqe3ww.streamlit.app/"
REPO_URL = "https://github.com/Wira42069/Data-Mining"
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "KNN", "XGBoost"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def rate(ctx, feature, category):
    df = ctx["churn_by_cat"]
    return float(df[(df.feature == feature) & (df.category == category)].churn_rate.iloc[0])


def tuned(ctx):
    cv = ctx["cv"]
    return cv[cv["model"].isin(MODELS)].sort_values("recall_at_floor_mean", ascending=False).reset_index(drop=True)


def cv_row(ctx, variant):
    cv = ctx["cv"]
    return cv[cv.variant == variant].iloc[0]


def short(variant):
    return variant.replace(" | ", " + ")


def is_lr(variant):
    return variant.startswith("Logistic Regression")


# ---------------------------------------------------------------------------
# derived statements used in several places
# ---------------------------------------------------------------------------
def comparison_sentence(ctx):
    tr = ctx["test"]
    top, gain, margin = tr["top_cv_variant"], tr["gain_top_vs_lr"], tr["margin"]
    if tr["top_beats_lr_by_margin"]:
        return (f"The best cross-validated variant, {short(top)}, caught {pct(tr['cv_recall_at_floor_top'])} of churners, "
                f"{gain * 100:+.1f} points above the plain Logistic Regression benchmark and more than the frozen margin "
                f"of {margin * 100:.1f} points.")
    if is_lr(top):
        return (f"The best cross-validated variant was itself a tuned Logistic Regression ({short(top)}, "
                f"{pct(tr['cv_recall_at_floor_top'])} of churners caught), only {gain * 100:+.1f} points above the "
                "untuned benchmark; none of the more complex models did better.")
    return (f"The best cross-validated variant, {short(top)}, caught {pct(tr['cv_recall_at_floor_top'])} of churners, "
            f"only {gain * 100:+.1f} points more than a plain Logistic Regression benchmark. That gain is smaller than "
            f"the frozen margin of {margin * 100:.1f} points, so no complex model clearly beat the simple benchmark.")


def choice_sentence(ctx):
    tr = ctx["test"]
    if tr["selected_variant"] == tr["top_cv_variant"]:
        return f"Following the frozen selection rule, we chose {short(tr['selected_variant'])} as the final model."
    return (f"Following the frozen selection rule, we chose {short(tr['selected_variant'])}: it scores within the margin "
            "of the top variant and is the easiest to explain.")


def precision_phrase(ctx):
    t, ci, floor = ctx["test"]["test"], ctx["test"]["test_ci95"], ctx["floor"]
    prec, (lo, hi) = t["precision_at_threshold"], ci["precision_at_threshold"]
    if abs(prec - floor) <= 0.03:
        return f"close to the {floor:.0%} target that was fixed on training data"
    if prec > floor:
        return f"above the {floor:.0%} target that was fixed on training data"
    extra = f", although its 95% CI ({pct(lo, 0)}–{pct(hi, 0)}) still includes {floor:.0%}" if lo <= floor else ""
    return f"below the {floor:.0%} target that was fixed on training data{extra}"


# Plain-language names of the SHAP attribute groups (config.FEATURE_GROUPS in the project).
GROUP_WORDS = {
    "Tenure & total charges": "tenure",
    "Services & monthly charges": "the services a customer has (which set the monthly bill)",
    "Contract": "the contract type",
    "Partner & dependents": "having a partner or dependents",
    "Payment method": "the payment method",
    "Paperless billing": "paperless billing",
    "Senior citizen": "senior-citizen status",
    "Gender": "gender",
}
ADDONS = ["Online Security", "Online Backup", "Device Protection", "Tech Support", "Streaming TV", "Streaming Movies"]


def group_words(groups):
    return join(GROUP_WORDS.get(g, g.lower()) for g in groups)


def members_text(members):
    m = members.split("; ")
    if all(a in m for a in ADDONS):
        m = [x for x in m if x not in ADDONS] + ["the six add-on services"]
    return join(m)


def segment_text(group, label):
    """Readable name of a customer segment, e.g. 'a tenure of 0–6 months'."""
    lab = dash(label)
    if group == "Contract":
        return "a " + lab.lower().replace("one year", "one-year").replace("two year", "two-year") + " contract"
    if group == "Tenure & total charges":
        return f"a tenure of {lab}"
    if group == "Services & monthly charges":
        return {"Fiber optic internet": "fibre-optic internet", "no internet": "no internet service"}.get(lab, lab)
    if group == "Payment method":
        return "payment by " + lab.lower()
    if group == "Paperless billing":
        return "paperless billing" if lab == "paperless" else "a paper bill"
    if group == "Partner & dependents":
        return "dependents" if lab == "has dependents" else "no dependents"
    return lab


def dash(text):
    """En dash in number ranges only ('0-6 months' -> '0–6 months', 'Month-to-month' unchanged)."""
    return re.sub(r"(\d)-(\d)", r"\1–\2", str(text))


def sgn(x, d=2):
    """Signed number with a true minus sign, e.g. +0.42 / −0.92."""
    return f"{x:+.{d}f}".replace("-", "−")


def seg_value(ctx, group, segment):
    s = ctx["shap_seg"]
    return float(s[(s.group == group) & (s.segment == segment)].mean_shap.iloc[0])


def shap_directions(ctx, n=4, min_abs=0.05):
    """Strongest raising / lowering segment of each group, ranked across groups (mean group SHAP, test set)."""
    seg = ctx["shap_seg"]
    up = seg.loc[seg.groupby("group").mean_shap.idxmax()]
    down = seg.loc[seg.groupby("group").mean_shap.idxmin()]
    up = up[up.mean_shap >= min_abs].sort_values("mean_shap", ascending=False).head(n)
    down = down[down.mean_shap <= -min_abs].sort_values("mean_shap").head(n)
    return up, down


def sensitive_text(ctx):
    sg, ab = ctx["subgroups"], ctx["ablation"].set_index("setting")
    g = sg[sg.attribute == "Gender"].set_index("group")
    s = sg[sg.attribute == "Senior Citizen"].set_index("group")
    base = ab.iloc[0]
    sd = base.recall_at_floor_std
    delta = {k: ab.loc[k, "recall_at_floor_mean"] - base.recall_at_floor_mean for k in ab.index[1:]}

    def similar(a, b, tol=0.05):
        return "similar" if abs(a - b) < tol else f"{abs(a - b) * 100:.0f} points apart"

    gf, gm = g.loc["Female"], g.loc["Male"]
    sy, sn = s.loc["Yes"], s.loc["No"]
    return [
        f"**Gender.** Women and men churn at similar rates in the test set ({pct(gf.churn_rate, 0)} and "
        f"{pct(gm.churn_rate, 0)}). The model's precision for the two groups is "
        f"{similar(gf.precision_at_threshold, gm.precision_at_threshold)} ({pct(gf.precision_at_threshold, 0)} and "
        f"{pct(gm.precision_at_threshold, 0)}), recall is {similar(gf.recall_at_threshold, gm.recall_at_threshold)} "
        f"({pct(gf.recall_at_threshold, 0)} and {pct(gm.recall_at_threshold, 0)}) and ROC-AUC is {gf.roc_auc:.3f} and "
        f"{gm.roc_auc:.3f}. Removing Gender changes cross-validated recall at the floor by "
        f"{delta['Without Gender'] * 100:+.1f} points, far less than the fold-to-fold SD ({sd * 100:.1f} points). "
        "Gender therefore adds nothing to the model.",
        f"**Senior Citizen.** Seniors churn much more often ({pct(sy.churn_rate, 0)} against {pct(sn.churn_rate, 0)} in "
        f"the test set), so the model flags a larger share of them ({pct(sy.flagged / sy.customers, 0)} against "
        f"{pct(sn.flagged / sn.customers, 0)}). Precision for flagged seniors is {pct(sy.precision_at_threshold, 0)} "
        f"against {pct(sn.precision_at_threshold, 0)}, and ROC-AUC is {sy.roc_auc:.3f} against {sn.roc_auc:.3f}. "
        f"Removing Senior Citizen changes recall at the floor by {delta['Without Senior Citizen'] * 100:+.1f} points, "
        f"and removing both attributes by {delta['Without Gender and Senior Citizen'] * 100:+.1f} points, again well "
        "within the fold-to-fold variation.",
        f"The test groups are small (for example {int(sy.customers)} seniors), so differences of a few points are within "
        "normal sampling noise. We found no sign that the model works clearly worse for any of these groups. Because "
        "the demographic attributes add little or nothing to performance, the next version could drop them; until "
        "then the team should keep monitoring precision and recall per group. Being flagged leads to a retention "
        "offer, so a higher flag rate for seniors mainly reflects their higher churn rate rather than a penalty.",
    ]


def criteria(ctx):
    tr, t = ctx["test"], ctx["test"]["test"]
    dummy = cv_row(ctx, "Dummy (stratified)")
    sel = cv_row(ctx, tr["selected_variant"])
    imp = ctx["shap_imp"]
    rows = []

    beats_dummy = tr["cv_recall_at_floor_top"] > dummy.recall_at_floor_mean
    beats_lr = tr["gain_top_vs_lr"] > 0
    rows.append([
        "1. The best model beats the dummy baseline and the LR benchmark on recall at the floor",
        f"Best variant {tr['cv_recall_at_floor_top']:.3f}; dummy {dummy.recall_at_floor_mean:.3f}; LR benchmark "
        f"{tr['lr_benchmark_cv_recall_at_floor']:.3f}",
        "Yes" if beats_dummy and beats_lr else ("Partly" if beats_dummy else "No")])

    by_margin = tr["top_beats_lr_by_margin"] and tr["top_beats_lr_by_fold_std"]
    rows.append([
        "2. The gain over the LR benchmark exceeds the frozen margin and the fold-to-fold SD",
        f"Gain {tr['gain_top_vs_lr']:+.3f} against a margin of {tr['margin']:.3f}; paired gain "
        f"{tr['paired_top_minus_lr_mean']:+.3f}, ahead in {tr['paired_top_wins_folds']} of 5 folds",
        "Yes" if by_margin else "No"])

    roc, pr = round(float(sel.roc_auc_mean), 3), round(float(sel.pr_auc_mean), 3)
    roc_ok, pr_ok = roc >= tr["roc_auc_target"], pr >= tr["pr_auc_target"]
    gaps = []
    if not roc_ok:
        gaps.append(f"ROC-AUC by {tr['roc_auc_target'] - roc:.3f}")
    if not pr_ok:
        gaps.append(f"PR-AUC by {tr['pr_auc_target'] - pr:.3f}")
    rows.append([
        "3. The selected model meets the ROC-AUC and PR-AUC targets",
        f"CV ROC-AUC {roc:.3f} (target ≥ {tr['roc_auc_target']:.3f}); CV PR-AUC {pr:.3f} (target ≥ "
        f"{tr['pr_auc_target']:.3f}); test ROC-AUC {t['roc_auc']:.3f}, PR-AUC {t['pr_auc']:.3f}",
        "Yes" if roc_ok and pr_ok else "Missed " + " and ".join(gaps)])

    rows.append([
        "4. Test results are reported with 95% bootstrap confidence intervals",
        f"{ctx['n_boot']:,} stratified resamples of the {t['customers']:,} test customers ({{tab:test}})", "Yes"])
    rows.append([
        "5. SHAP identifies the attributes that drive the predictions",
        f"Global, per-segment and local explanations; strongest attribute groups: {join(imp.group.head(3))}", "Yes"])
    demo_ok = (ctx["assets"] / "app_profile_a.png").exists()
    rows.append([
        "6. The demo runs and shows a calibrated risk score with its main factors",
        "Streamlit app tested with the example profiles and an eight-customer list ({fig:app1}, {fig:app2})"
        if demo_ok else "Streamlit app", "Yes" if demo_ok else "Not checked"])
    return rows


def criteria_text(ctx, rows):
    met = sum(r[2] == "Yes" for r in rows)
    tr = ctx["test"]
    text = f"{met} of the {len(rows)} criteria were met. "
    if not (tr["top_beats_lr_by_margin"] and tr["top_beats_lr_by_fold_std"]):
        text += ("The criterion that was clearly not met is the central performance claim: no model beat plain "
                 "Logistic Regression by more than the natural variation between folds. We report this as a finding "
                 "rather than hiding it. Freezing the margin before tuning is what makes the statement credible: "
                 "otherwise the best of 17 tuned variants could have been declared a winner on a gain that is mostly "
                 "noise. ")
    if rows[2][2] != "Yes":
        text += ("The AUC targets were set to the benchmark's own scores, so a tuned version of the same model lands "
                 "almost exactly on them; a shortfall in the third decimal is far smaller than the fold-to-fold SD of "
                 "the AUCs (about 0.01–0.02) and is best read as a tie. ")
    return text.strip()


# ---------------------------------------------------------------------------
# Executive summary
# ---------------------------------------------------------------------------
def executive_summary(ctx):
    t, ci = ctx["test"]["test"], ctx["test"]["test_ci95"]
    imp = ctx["shap_imp"]
    return [
        f"A fictional telecom company lost {ctx['churned']:,} of its {ctx['rows']:,} customers "
        f"({pct(ctx['churn_rate'])}) in one quarter. Its retention team can contact only some customers, so it needs "
        "to know who is most likely to leave. Using the IBM Telco Customer Churn sample data and the full KDD process, "
        "we built and compared classification models that rank customers by churn risk.",
        f"Every model was judged by the same business rule, frozen before tuning: rank customers by risk and flag them "
        f"while at least {ctx['floor']:.0%} of flagged customers really churn, then catch as many churners as possible "
        "(recall at a 70% precision floor). We tuned 17 variants (six classifiers × three ways of handling class "
        "imbalance) on the same five cross-validation folds. " + comparison_sentence(ctx) + " " + choice_sentence(ctx),
        f"On {t['customers']:,} held-out test customers, the model flagged {t['flagged']} as high risk; "
        f"{t['true_positives']} of them churned (precision {pct(t['precision_at_threshold'])}, 95% CI "
        f"{pct(ci['precision_at_threshold'][0], 0)}–{pct(ci['precision_at_threshold'][1], 0)}). They make up "
        f"{pct(t['recall_at_threshold'])} of all {t['churners']} test churners. ROC-AUC was {t['roc_auc']:.3f} and PR-AUC "
        f"{t['pr_auc']:.3f}, and the predicted probabilities are well calibrated.",
        f"SHAP shows that {group_words(imp.group.head(4))} drive the risk scores most; gender and senior-citizen "
        "status contribute almost nothing. A Streamlit demo turns the model "
        "into a tool that scores a customer or a customer list, explains each score and suggests retention actions. "
        "We recommend using the high-risk list as the quarterly call list, focusing offers on new month-to-month "
        "customers, and measuring the effect of offers with a control group.",
    ]


# ---------------------------------------------------------------------------
# Chapter 4
# ---------------------------------------------------------------------------
def robustness_section(R, ctx):
    """4.9: stage 07 checks (training data only, added after the single test evaluation)."""
    rb = ctx.get("robust")
    if not rb:
        return
    nested, proc, budget, lrv = ctx["robust_nested"], ctx["robust_proc"], ctx["robust_budget"], ctx["robust_lr"]
    margin = rb["margin"]
    R.h2("4.9 Robustness Checks")
    R.p("Two weaknesses of the comparison in Section 4.4 are that every model's hyperparameters were tuned and "
        "scored on the same five folds, which flatters the top variants, and that each model got only 20 random-search "
        "candidates, which could hold back the models with the largest search spaces. Stage 07 "
        "(scripts/07_robustness_checks.py) checks both, and checks whether the selected Logistic Regression depends "
        "on the two charge columns that are almost collinear with the others. These checks were added after the "
        "single test evaluation, so they use the training set only and do not change the final model or its test "
        "result; they show how much trust the selection deserves.")

    # Nested CV ------------------------------------------------------------
    lr = nested.set_index("model").loc["Logistic Regression"]
    others = nested[nested.model != "Logistic Regression"]
    beats = others[others.nested_mean - lr.nested_mean > margin]
    R.p("**Nested cross-validation.** For the best variant of each model, the random search was repeated inside each "
        "of the five training folds (three inner folds, 20 candidates), and the chosen settings were scored on the "
        f"held-out outer fold, which the search never saw ({{tab:nested}}, {{fig:nested}}). The gap between the stage 03 "
        f"score and the nested score is the optimism of tuning and scoring on the same folds. It averaged "
        f"{rb['mean_optimism'] * 100:+.1f} points, but it was uneven: at most "
        f"{nested.head(3).optimism.max() * 100:.1f} points for the three best models "
        f"({join(nested.head(3).model)}) and up to {nested.optimism.max() * 100:.1f} points for "
        f"{nested.loc[nested.optimism.idxmax(), 'model']}, probably because "
        "its many possible settings let the search fit noise in the tuning folds. The ranking of the models did not change much, and the gaps at the top stay far smaller than the "
        f"fold-to-fold spread (SD {nested.head(3).nested_std.min() * 100:.0f} to "
        f"{nested.head(3).nested_std.max() * 100:.0f} points). "
        + (f"Under nested CV, {rb['nested_top_model']} scored highest ({pct(nested.iloc[0].nested_mean)}). "
           if rb["nested_top_model"] != "Logistic Regression" else
           f"Logistic Regression stays on top under nested CV ({pct(lr.nested_mean)}). ")
        + (f"No model beat Logistic Regression ({pct(lr.nested_mean)}) by more than the frozen margin of "
           f"{margin * 100:.1f} points; the closest, {rb['nested_best_other_model']}, differs by "
           f"{rb['nested_best_other_minus_lr'] * 100:+.1f} points. The tie of Section 4.5 therefore holds without "
           "the optimism of the stage 03 scores." if beats.empty else
           f"{join(beats.model)} beat Logistic Regression by more than the frozen margin under nested CV, so the tie "
           "found in Section 4.5 depends on how the models were scored and should be read with care."))
    R.table("nested", "Stage 03 cross-validation versus nested cross-validation (recall at 70% precision, mean ± SD "
            "over 5 outer folds; best variant per model).",
            ["Variant", "Stage 03 CV", "Nested CV", "Optimism", "PR-AUC", "ROC-AUC"],
            [[r.variant, f"{r.flat_cv_mean:.3f} ± {r.flat_cv_std:.3f}", f"{r.nested_mean:.3f} ± {r.nested_std:.3f}",
              f"{r.optimism * 100:+.1f} pts", f"{r.nested_pr_auc:.3f}", f"{r.nested_roc_auc:.3f}"]
             for r in nested.itertuples()],
            widths_cm=[5.0, 2.6, 2.6, 1.9, 1.7, 1.7], font_size=8.5, align="lccccc")
    fig = ctx["figs"] / "robust_nested_vs_flat.png"
    if fig.exists():
        R.figure(fig, "nested", "Stage 03 scores (open circles) and nested scores (filled) for each model's best "
                 "variant; bars show ±1 SD over the five folds.", 14.0)
    choices = rb["procedure_choices"]
    R.p("Nested CV can also score the whole procedure rather than one model: in each outer fold, keep the model with "
        "the best inner score and score it on the outer fold. That procedure picked "
        f"{join(f'{m} ({n} of 5 folds)' for m, n in choices.items())} and reached {pct(rb['procedure_mean'])} "
        f"(SD {rb['procedure_std'] * 100:.1f} points), against {pct(proc.lr_outer_score.mean())} for always using "
        "Logistic Regression. " + ("Picking the winner by score therefore gains nothing over the simple model, which "
        "supports the decision to prefer it." if rb["procedure_mean"] - proc.lr_outer_score.mean() <= margin else
        "Picking the winner by score gains more than the frozen margin here, which is a reason to revisit the "
        "selection rule in future work."))

    # Search budget ---------------------------------------------------------
    rows, gains = [], []
    for variant, block in budget.groupby("variant", sort=False):
        small, big = block.sort_values("n_iter").iloc[0], block.sort_values("n_iter").iloc[-1]
        gains.append((variant, big.recall_at_floor_mean - small.recall_at_floor_mean, big.recall_at_floor_mean))
        rows.append([variant, f"{small.recall_at_floor_mean:.3f} ± {small.recall_at_floor_std:.3f}",
                     f"{big.recall_at_floor_mean:.3f} ± {big.recall_at_floor_std:.3f}",
                     f"{(big.recall_at_floor_mean - small.recall_at_floor_mean) * 100:+.1f} pts"])
    n_big = int(budget.n_iter.max())
    sel_cv = cv_row(ctx, ctx["test"]["selected_variant"]).recall_at_floor_mean
    still_behind = all(score - sel_cv <= margin for _, _, score in gains)
    R.p(f"**Search budget.** Random Forest and XGBoost have the largest search spaces, so their searches were rerun "
        f"with {n_big} candidates instead of 20 (the first 20 candidates are the same as before) "
        f"({{tab:budget}}). The extra search changed their scores by "
        f"{join(f'{g * 100:+.1f} points ({short(v)})' for v, g, _ in gains)}. "
        + (f"Neither comes within reach of beating the selected model ({sel_cv:.3f}) by the frozen margin, so the "
           "result of Section 4.5 is not an artefact of a small search." if still_behind else
           "With the larger search at least one of them beats the selected model by more than the frozen margin, so "
           "the comparison was limited by the search budget."))
    R.table("budget", f"Effect of a larger random search (recall at 70% precision, 5-fold CV).",
            ["Variant", "20 candidates", f"{n_big} candidates", "Change"], rows,
            widths_cm=[6.0, 3.3, 3.3, 2.4], font_size=9, align="lccc")

    # LR variants -------------------------------------------------------------
    sel = lrv.iloc[0]
    rest = lrv.iloc[1:]
    R.p("**Penalty and collinear attributes.** The selected model uses an L1 penalty with weak regularisation "
        "while Monthly Charges is almost the sum of the service prices and Total Charges follows tenure "
        "(Section 4.7). Refitting it with an L2 penalty only, without Total Charges, or without Monthly Charges "
        f"({{tab:lrvar}}) changed recall at 70% precision by at most {rb['lr_variants_max_abs_paired_diff'] * 100:.1f} "
        "points on average across the same five folds (paired differences). "
        + ("With an L2 penalty the fold scores are identical: at the selected weak regularisation the two "
           "penalties give practically the same model. " if abs(rest.iloc[0].paired_diff_mean) < 1e-9 and
           rest.iloc[0].paired_diff_std < 1e-9 else "")
        + ("The model's performance therefore does not rest on the collinear columns or on the choice of penalty, "
           "and dropping one charge column would make the coefficients easier to read at no cost."
           if rb["lr_variants_max_abs_paired_diff"] <= margin else
           "At least one of these changes moves the score by more than the frozen margin, so the collinear columns "
           "matter for this model."))
    R.table("lrvar", "Logistic Regression variants (5-fold CV on the training set; difference is paired by fold "
            "against the selected model).",
            ["Setting", "Recall@70%P", "PR-AUC", "ROC-AUC", "Diff. vs selected"],
            [["Selected model", f"{sel.recall_at_floor_mean:.3f} ± {sel.recall_at_floor_std:.3f}",
              f"{sel.pr_auc_mean:.3f}", f"{sel.roc_auc_mean:.3f}", "—"]] +
            [[r.setting, f"{r.recall_at_floor_mean:.3f} ± {r.recall_at_floor_std:.3f}", f"{r.pr_auc_mean:.3f}",
              f"{r.roc_auc_mean:.3f}", f"{r.paired_diff_mean * 100:+.1f} ± {r.paired_diff_std * 100:.1f} pts"]
             for r in rest.itertuples()],
            widths_cm=[4.6, 3.0, 2.0, 2.0, 3.4], font_size=9, align="lcccc")


def chapter4(R, ctx):
    R.set_chapter(4)
    figs = ctx["figs"]
    tr, t, ci = ctx["test"], ctx["test"]["test"], ctx["test"]["test_ci95"]
    floor = ctx["floor"]
    tv = tuned(ctx)
    sel_name = tr["selected_variant"]
    sel = cv_row(ctx, sel_name)
    R.h1("Chapter 4  Implementation and Evaluation")

    # 4.1 ------------------------------------------------------------------
    R.h2("4.1 Implementation")
    R.p("The project is implemented in Python as a small package (src/) and seven numbered scripts (scripts/), "
        "listed in Table 3.1. Shared settings such as column lists, the random seed and file locations live in one "
        "configuration module, so every script uses the same values. The core of the implementation is the model "
        "pipeline, which chains the optional SMOTE-NC step, the preprocessor and the classifier so that "
        "cross-validation refits all three on each training fold (simplified from src/models.py):")
    R.code('''
def build_pipeline(model_name, strategy, scale_pos_weight=1.0):
    steps = []
    if strategy == "smote":                       # oversample churners, training folds only
        steps.append(("smote", SMOTENC(categorical_features=CATEGORICAL_FEATURES,
                                       random_state=42)))
    steps.append(("prep", build_preprocessor()))  # one-hot encode + standardise
    steps.append(("clf", make_estimator(model_name, strategy, scale_pos_weight)))
    return imblearn.pipeline.Pipeline(steps)
''')
    R.p("The main metric is a short function (src/metrics.py) wrapped as a scikit-learn scorer, so exactly the same "
        "definition is used for tuning, comparison and testing:")
    R.code('''
def recall_at_precision_floor(y_true, y_score, floor=0.70):
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ok = precision >= floor
    return recall[ok].max() if ok.any() else 0.0
''')
    search_min = tv["search_time_s"].sum() / 60
    R.p(f"Each variant is tuned with RandomizedSearchCV (20 candidates × 5 folds), scored with all six metrics and "
        f"refitted on the main metric. On a laptop with little free memory (three parallel worker processes where "
        f"memory allowed, one otherwise) the full search took about {search_min:.0f} minutes. Each finished variant "
        "is cached on disk, so an interrupted run resumes where it stopped, and if a worker process runs out of "
        "memory the variant is retried in a single process. The selected model is stored as a single ChurnRiskModel object holding the fitted pipeline, the "
        "Platt calibrator and the risk thresholds; the SHAP stage and the demo both load this object.")

    # 4.2 ------------------------------------------------------------------
    R.h2("4.2 Exploratory Findings")
    R.p(f"{{fig:balance}} shows the class balance: {ctx['churned']:,} customers churned and {ctx['stayed']:,} stayed. "
        f"{{fig:bycat}} shows how the churn rate varies across attributes, with the overall rate "
        f"({pct(ctx['churn_rate'])}) as a reference line.")
    R.figure(figs / "eda_class_balance.png", "balance", "Class balance of the target (all 7,043 customers).", 12)
    R.figure(figs / "eda_churn_rate_by_category.png", "bycat",
             "Churn rate by contract, internet service, payment method, support and demographic attributes.", 15.5)
    R.p("Several clear patterns emerge:")
    R.bullets([
        f"**Contract.** Month-to-month customers churn at {pct(rate(ctx, 'Contract', 'Month-to-month'), 0)}, against "
        f"{pct(rate(ctx, 'Contract', 'One year'), 0)} on one-year and {pct(rate(ctx, 'Contract', 'Two year'), 0)} on "
        "two-year contracts.",
        f"**Internet service.** Fibre-optic customers churn at {pct(rate(ctx, 'Internet Service', 'Fiber optic'), 0)}, "
        f"DSL customers at {pct(rate(ctx, 'Internet Service', 'DSL'), 0)} and customers without internet at "
        f"{pct(rate(ctx, 'Internet Service', 'No'), 0)}.",
        f"**Payment.** Customers paying by electronic check churn at "
        f"{pct(rate(ctx, 'Payment Method', 'Electronic check'), 0)}, about three times the rate of customers on "
        f"automatic bank transfer ({pct(rate(ctx, 'Payment Method', 'Bank transfer (automatic)'), 0)}) or credit card "
        f"({pct(rate(ctx, 'Payment Method', 'Credit card (automatic)'), 0)}).",
        f"**Add-on services.** Internet customers without Tech Support or Online Security churn at about "
        f"{pct(rate(ctx, 'Tech Support', 'No'), 0)}, against {pct(rate(ctx, 'Tech Support', 'Yes'), 0)} with Tech Support.",
        f"**Demographics.** Senior citizens churn at {pct(rate(ctx, 'Senior Citizen', 'Yes'), 0)} against "
        f"{pct(rate(ctx, 'Senior Citizen', 'No'), 0)}; customers with dependents rarely churn "
        f"({pct(rate(ctx, 'Dependents', 'Yes'), 0)}). Gender makes almost no difference "
        f"({pct(rate(ctx, 'Gender', 'Female'), 1)} for women, {pct(rate(ctx, 'Gender', 'Male'), 1)} for men).",
    ])
    tb = ctx["tenure_bands"]
    R.p(f"Tenure matters most of all ({{fig:tenure}}): {pct(tb['mean'].iloc[0], 0)} of customers in their first six "
        f"months churned, against {pct(tb['mean'].iloc[-1], 0)} of customers with more than four years. {{fig:numeric}} "
        "shows that churners have short tenure and higher monthly charges. The stated churn reasons ({fig:reasons}), "
        "which are not used as model inputs, point to competitors (faster downloads, more data, better offers and "
        "devices) and to the attitude of support staff.")
    R.figure(figs / "eda_churn_by_tenure_band.png", "tenure", "Churn rate by tenure band.", 11)
    R.figure(figs / "eda_numeric_distributions.png", "numeric",
             "Distributions of the numeric attributes for churned and retained customers.", 15.5)
    R.figure(figs / "eda_churn_reasons.png", "reasons",
             "Most common stated churn reasons (context only; excluded from modelling as leakage).", 13)

    # 4.3 ------------------------------------------------------------------
    R.h2("4.3 Baselines and Frozen Criteria")
    b = ctx["baseline"].set_index("model")
    rows = []
    for name in b.index:
        r = b.loc[name]
        rows.append([name] + [f"{r[m + '_mean']:.3f} ± {r[m + '_std']:.3f}" for m in
                              ["recall_at_floor", "pr_auc", "roc_auc", "precision", "recall", "f1"]])
    R.p("Stage 02 evaluates the two baselines before any other model is trained ({tab:baselines}).")
    R.table("baselines", "Baseline results on the training set (5-fold CV, mean ± SD).",
            ["Model", "Recall@70%P", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"], rows,
            widths_cm=[3.6, 2.1, 2.1, 2.1, 2.0, 2.0, 2.1], font_size=8)
    fc = ctx["floor_check"]
    flagged70 = fc[fc.precision_floor.round(2) == round(floor, 2)].customers_flagged_per_100.iloc[0]
    R.p(f"The dummy model never reaches 70% precision, so its recall at the floor is zero and its ROC-AUC is about 0.5. "
        f"Plain Logistic Regression already ranks customers well (ROC-AUC "
        f"{b.loc['Logistic Regression benchmark', 'roc_auc_mean']:.3f}). {{tab:floorcheck}} shows how its out-of-fold "
        f"recall changes with the precision floor. At 70% it catches {pct(ctx['lr_oof'])} of churners while flagging "
        f"about {flagged70:.0f} of every 100 customers, a realistic call-list size, so the floor was kept.")
    R.table("floorcheck", "Out-of-fold recall of the LR benchmark at different precision floors (training set).",
            ["Precision floor", "Recall at floor", "Customers flagged per 100"],
            [[pct(r.precision_floor, 0), pct(r.recall_at_floor), f"{r.customers_flagged_per_100:.1f}"]
             for r in fc.itertuples()], widths_cm=[4, 4, 5], font_size=9, align="ccc")
    R.figure(figs / "baseline_pr_curve.png", "basepr",
             "Out-of-fold precision–recall curve of the LR benchmark with the 70% precision floor.", 11.5)
    R.p(f"The benchmark's main metric varies considerably between folds (SD {ctx['lr_cv_std']:.3f}). Recall at a fixed "
        "precision is a single point on the PR curve, and with about 300 churners per validation fold a handful of "
        "customers can move it by several points. Because the frozen margin is the larger of 0.02 and this SD, the "
        f"margin became {ctx['margin']:.3f}: a model must beat the benchmark's {ctx['lr_cv']:.3f} by more than "
        f"{ctx['margin'] * 100:.1f} recall points (reaching {ctx['success_threshold']:.3f}) to count as clearly better. "
        "These values were frozen before any other model was trained (Table 3.5).")

    # 4.4 ------------------------------------------------------------------
    R.h2("4.4 Model Comparison (Cross-Validation)")
    R.p("{tab:cvall} lists all 17 tuned variants and the two baselines, sorted by the main metric, and "
        "{fig:cvdots} shows the main metric with its fold-to-fold spread.")
    order = list(tv["variant"]) + ["Logistic Regression benchmark", "Dummy (stratified)"]
    rows, bold = [], []
    for i, v in enumerate(order):
        r = cv_row(ctx, v)
        rows.append([short(v), f"{r.recall_at_floor_mean:.3f} ± {r.recall_at_floor_std:.3f}",
                     f"{r.pr_auc_mean:.3f}", f"{r.roc_auc_mean:.3f}", f"{r.precision_mean:.3f}",
                     f"{r.recall_mean:.3f}", f"{r.f1_mean:.3f}"])
        if v == sel_name:
            bold.append(i)
    R.table("cvall", "Cross-validation results for all variants, sorted by the main metric (training set, 5 folds). "
                     "Precision, recall and F1 are at each model's default threshold. The selected variant is in bold.",
            ["Variant", "Recall@70%P (mean ± SD)", "PR-AUC", "ROC-AUC", "Prec.", "Recall", "F1"], rows,
            widths_cm=[5.2, 3.2, 1.6, 1.6, 1.4, 1.4, 1.4], font_size=8, bold_rows=bold, align="lcccccc")
    R.figure(figs / "cv_recall_at_floor.png", "cvdots",
             "Main metric for every variant: mean ± 1 SD over five folds. Solid line: LR benchmark; dotted line: "
             "benchmark + frozen margin.", 14.5)

    model_best = tv.groupby("model")["recall_at_floor_mean"].max().sort_values(ascending=False)
    spread = tv["recall_at_floor_mean"].iloc[0] - tv["recall_at_floor_mean"].iloc[4]
    typical_sd = tv["recall_at_floor_std"].head(5).mean()
    weakest, second_weakest = model_best.index[-1], model_best.index[-2]
    weak_gap = model_best.iloc[-2] - model_best.iloc[-1]
    R.p("**Ranking of models.** Taking the best variant of each model, the order on the main metric is " +
        join(f"{m} ({pct(v)})" for m, v in model_best.items()) + ". "
        f"The five best variants lie within {spread * 100:.1f} points of each other, less than the typical "
        f"fold-to-fold SD of {typical_sd * 100:.1f} points, so their order is not reliable. " +
        (f"{weakest} is clearly the weakest model, {weak_gap * 100:.0f} points behind {second_weakest}."
         if weak_gap > 0.05 else f"{weakest} ranks last."))

    piv = tv.pivot(index="model", columns="strategy_key", values="recall_at_floor_mean")
    smote_lower = int((piv["smote"] < piv["none"]).sum())
    cw = piv["class_weight"].dropna()
    cw_lower = int((cw < piv.loc[cw.index, "none"]).sum())
    dflt = tv.groupby("strategy_key")[["precision_mean", "recall_mean"]].mean()
    R.p(f"**Effect of the imbalance strategies.** SMOTE-NC lowered the main metric for {smote_lower} of the 6 models, and "
        f"class weights lowered it for {cw_lower} of the {len(cw)} models that support them (KNN has no class-weight "
        "option). In other words, resampling and reweighting did not help the models rank customers. What they do "
        "is shift the scores upwards: at the default threshold, average recall rises from "
        f"{pct(dflt.loc['none', 'recall_mean'], 0)} (original data) to {pct(dflt.loc['class_weight', 'recall_mean'], 0)} "
        f"(class weights) and {pct(dflt.loc['smote', 'recall_mean'], 0)} (SMOTE-NC), while average precision falls from "
        f"{pct(dflt.loc['none', 'precision_mean'], 0)} to {pct(dflt.loc['class_weight', 'precision_mean'], 0)} and "
        f"{pct(dflt.loc['smote', 'precision_mean'], 0)} (last three columns of {{tab:cvall}}). The same effect can be "
        "obtained by simply lowering the threshold. Comparing models by F1 at the default threshold would therefore "
        "mostly reward the imbalance strategy rather than the quality of the ranking, which is why the main metric "
        "fixes the operating point by a business rule instead.")
    R.p(f"**Threshold-free metrics.** Across the 17 variants, ROC-AUC ranges from {tv.roc_auc_mean.min():.3f} to "
        f"{tv.roc_auc_mean.max():.3f} and PR-AUC from {tv.pr_auc_mean.min():.3f} to {tv.pr_auc_mean.max():.3f}. "
        "The out-of-fold curves of the best variant of each model ({fig:cvpr} and {fig:cvroc}) lie almost on top of "
        "each other; only the decision tree and KNN sit visibly lower around the 70% precision floor. The models "
        "therefore extract largely the same signal from these 19 attributes." +
        (f" Notably, {short(tv.loc[tv.pr_auc_mean.idxmax(), 'variant'])} has the highest PR-AUC "
         f"({tv.pr_auc_mean.max():.3f}) yet not the highest recall at the floor: a better curve overall does not "
         "guarantee a better result at the one operating point the retention team cares about."
         if tv.pr_auc_mean.idxmax() != 0 else ""))
    R.figure(figs / "cv_pr_curves.png", "cvpr", "Out-of-fold precision–recall curves of the best variant per model.", 12.5)
    R.figure(figs / "cv_roc_curves.png", "cvroc", "Out-of-fold ROC curves of the best variant per model.", 12.5)

    # 4.5 ------------------------------------------------------------------
    R.h2("4.5 Model Selection")
    selt = ctx["selection"]
    n_within = int(selt.within_margin_of_top.sum())
    R.p(f"Applying the frozen rule: the top variant was **{short(tr['top_cv_variant'])}** with a mean recall at the floor "
        f"of {tr['cv_recall_at_floor_top']:.3f}. The margin is {tr['margin']:.3f}, so every variant scoring at least "
        f"{tr['cv_recall_at_floor_top'] - tr['margin']:.3f} counts as tied with it; {n_within} of the 17 variants qualify. "
        "Among them the rule prefers the most interpretable model family, which gives "
        f"**{short(sel_name)}** (CV recall at the floor {tr['cv_recall_at_floor_selected']:.3f} ± "
        f"{tr['cv_recall_at_floor_selected_std']:.3f}, ROC-AUC {sel.roc_auc_mean:.3f}, PR-AUC {sel.pr_auc_mean:.3f}).")
    pf = ctx["paired"]
    consistent = tr["paired_top_wins_folds"] >= 4 and tr["paired_top_minus_lr_mean"] > 0
    R.p(f"**Did any model beat the benchmark?** The top variant's mean gain over the plain LR benchmark was "
        f"{tr['gain_top_vs_lr'] * 100:+.1f} recall points, " +
        ("more than" if tr["top_beats_lr_by_margin"] else "well below") +
        f" the frozen margin ({tr['margin'] * 100:.1f} points). A paired, fold-by-fold comparison ({{tab:paired}}) is "
        "more sensitive because both models are scored on the same customers in each fold: the top variant was ahead "
        f"in {tr['paired_top_wins_folds']} of 5 folds, with a mean paired difference of "
        f"{tr['paired_top_minus_lr_mean'] * 100:+.1f} points (SD {tr['paired_top_minus_lr_std'] * 100:.1f}). "
        "This paired view was added as supporting evidence after the criteria were frozen and does not change the "
        "frozen rule. " +
        ("Even by this more lenient view the advantage is small. " if consistent else
         "By this view too the advantage is small and inconsistent. ") +
        ("We therefore conclude that, on this dataset, more complex models do not clearly outperform a "
         "well-specified Logistic Regression, and the frozen rule rightly picks the simpler, more transparent model."
         if not tr["top_beats_lr_by_margin"] else
         "The top variant therefore beats the benchmark by more than the frozen margin."))
    if tr["top_cv_variant"] == sel_name:  # one column when the top variant is also the selected one
        R.table("paired", "Fold-by-fold recall at the 70% precision floor (training folds).",
                ["Fold", "LR benchmark (untuned)", f"{short(sel_name)} (top and selected)", "Difference"],
                [[int(r.fold), f"{r.lr_benchmark:.3f}", f"{r.top_variant:.3f}", sgn(r.top_minus_lr, 3)]
                 for r in pf.itertuples()],
                widths_cm=[1.5, 4.0, 6.5, 2.5], font_size=9, align="cccc")
    else:
        R.table("paired", "Fold-by-fold recall at the 70% precision floor (training folds).",
                ["Fold", "LR benchmark", short(tr["top_cv_variant"]), short(sel_name), "Top − LR"],
                [[int(r.fold), f"{r.lr_benchmark:.3f}", f"{r.top_variant:.3f}", f"{r.selected:.3f}",
                  sgn(r.top_minus_lr, 3)] for r in pf.itertuples()],
                widths_cm=[1.5, 3.0, 4.3, 4.3, 2.5], font_size=9, align="ccccc")

    # 4.6 ------------------------------------------------------------------
    R.h2("4.6 Final Model and Test-Set Evaluation")
    params = ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in tr["params"].items())
    R.p(f"The selected variant ({params}) was refitted on all {ctx['train_n']:,} training customers. Platt scaling was "
        "fitted on its out-of-fold scores, and the high-risk threshold was frozen at a calibrated probability of "
        f"{tr['threshold_high']:.3f}, the point where out-of-fold precision reaches 70%. Out of fold, this threshold "
        f"flags {pct(tr['oof_flag_rate'])} of customers. The medium-risk threshold is the average churn rate "
        f"({tr['threshold_medium']:.3f}). The test set was then scored once ({{tab:test}}).")
    rows = [
        ["Recall at 70% precision (best point on the curve)", f"{t['recall_at_floor']:.3f}",
         f"{ci['recall_at_floor'][0]:.3f} – {ci['recall_at_floor'][1]:.3f}"],
        ["PR-AUC", f"{t['pr_auc']:.3f}", f"{ci['pr_auc'][0]:.3f} – {ci['pr_auc'][1]:.3f}"],
        ["ROC-AUC", f"{t['roc_auc']:.3f}", f"{ci['roc_auc'][0]:.3f} – {ci['roc_auc'][1]:.3f}"],
        ["Precision at the frozen threshold", f"{t['precision_at_threshold']:.3f}",
         f"{ci['precision_at_threshold'][0]:.3f} – {ci['precision_at_threshold'][1]:.3f}"],
        ["Recall at the frozen threshold", f"{t['recall_at_threshold']:.3f}",
         f"{ci['recall_at_threshold'][0]:.3f} – {ci['recall_at_threshold'][1]:.3f}"],
        ["F1 at the frozen threshold", f"{t['f1_at_threshold']:.3f}",
         f"{ci['f1_at_threshold'][0]:.3f} – {ci['f1_at_threshold'][1]:.3f}"],
        ["Customers flagged High risk", f"{t['flagged']} of {t['customers']:,}", "—"],
        ["Flagged customers who churned", f"{t['true_positives']} of {t['churners']} churners", "—"],
    ]
    R.table("test", f"Test-set results of the final model ({t['customers']:,} customers, {t['churners']} churners) with "
                    "95% bootstrap confidence intervals (1,000 stratified resamples).",
            ["Metric", "Test value", "95% CI"], rows, widths_cm=[6.8, 4.0, 4.4], font_size=9, align="lcc")
    cm = tr["confusion_matrix"]
    cv_mean, cv_sd = tr["cv_recall_at_floor_selected"], tr["cv_recall_at_floor_selected_std"]
    close = abs(t["recall_at_floor"] - cv_mean) <= cv_sd
    R.p(f"At the frozen threshold the model flags {t['flagged']} customers ({pct(t['flagged'] / t['customers'])} of the "
        f"test set, see {{fig:cm}}). {cm['tp']} of them really churned and {cm['fp']} would have stayed, so precision is "
        f"{pct(t['precision_at_threshold'])}, {precision_phrase(ctx)}. These {cm['tp']} customers are "
        f"{pct(t['recall_at_threshold'])} of all test churners; the other {cm['fn']} churners were not flagged. " +
        f"The test scores are {'somewhat lower than' if t['recall_at_floor'] < cv_mean else 'close to'} the "
        f"cross-validation estimates (recall at the floor {t['recall_at_floor']:.3f} against {cv_mean:.3f} ± {cv_sd:.3f}; "
        f"PR-AUC {t['pr_auc']:.3f} against {sel.pr_auc_mean:.3f}; ROC-AUC {t['roc_auc']:.3f} against "
        f"{sel.roc_auc_mean:.3f}). " +
        ("The recall difference is within one fold-to-fold SD, so it is consistent with ordinary sampling variation; "
         "a logistic regression with two tuned settings has little room to overfit. " +
         ("The slightly weaker ranking on the test customers is also why precision at the frozen threshold lands a "
          "little under the floor. " if t["precision_at_threshold"] < floor else "")
         if close else
         "The difference is larger than one fold-to-fold SD and should be kept in mind when using the model. ") +
        f"The confidence intervals are wide (for example {pct(ci['recall_at_threshold'][0], 0)}–"
        f"{pct(ci['recall_at_threshold'][1], 0)} for recall) because the test set contains only {t['churners']} churners.")
    R.figure(figs / "test_confusion_matrix.png", "cm", "Confusion matrix on the test set at the frozen high-risk threshold.", 9.5)
    R.figure(figs / "test_pr_curve.png", "testpr", "Test-set precision–recall curve with the frozen operating point.", 11.5)
    gap = tr["test_mean_predicted_risk"] - tr["test_observed_churn_rate"]
    R.p(f"**Calibration.** {{fig:calib}} compares predicted probabilities with observed churn rates in ten equal-size "
        "groups of test customers. The points lie close to the diagonal, and the mean predicted risk "
        f"({pct(tr['test_mean_predicted_risk'])}) " +
        ("matches" if abs(gap) < 0.02 else "is close to") +
        f" the observed churn rate ({pct(tr['test_observed_churn_rate'])}). A predicted 40% therefore means roughly 40%, "
        "which makes the probabilities in the demo meaningful to the retention team.")
    R.figure(figs / "test_calibration.png", "calib", "Calibration of the final model on the test set (ten equal-size groups).", 9.5)
    g = ctx["gains"]
    gi = g.set_index("top_share_contacted")
    R.p(f"**Cumulative gains.** If the team works down the list from the highest risk, contacting the riskiest 10% of "
        f"customers reaches {pct(gi.loc[0.1, 'share_of_churners_reached'], 0)} of all churners, the riskiest 20% reaches "
        f"{pct(gi.loc[0.2, 'share_of_churners_reached'], 0)} and the riskiest 30% reaches "
        f"{pct(gi.loc[0.3, 'share_of_churners_reached'], 0)} ({{fig:gainsfig}} and {{tab:gains}}). A random list would "
        "reach only 10%, 20% and 30%. This view helps when the size of the call list is fixed by capacity rather than "
        "by the precision floor.")
    R.table("gains", "Cumulative gains on the test set.",
            ["Top share contacted", "Customers", "Churners reached", "Share of churners", "Precision", "Lift"],
            [[pct(r.top_share_contacted, 0), r.customers_contacted, r.churners_reached,
              pct(r.share_of_churners_reached), pct(r.precision_in_contacted), f"{r.lift:.2f}"] for r in g.itertuples()],
            widths_cm=[3.2, 2.2, 2.8, 2.8, 2.2, 1.6], font_size=9, align="cccccc")
    R.figure(figs / "test_cumulative_gains.png", "gainsfig", "Cumulative gains of the final model on the test set.", 11.5)

    # 4.7 ------------------------------------------------------------------
    R.h2("4.7 Interpretation with SHAP")
    imp, feat, coll, unit = ctx["shap_imp"], ctx["shap_feat"], ctx["shap_coll"], ctx["shap_unit"]
    gi = imp.set_index("group")
    fi = feat.set_index("feature")
    svc = "Services & monthly charges"
    R.p("**Grouping related attributes.** Several attributes carry almost the same information. On the training set "
        f"the service attributes explain Monthly Charges almost completely (R² = {coll['r2_monthly_charges_from_services']:.4f}), "
        "because the monthly bill is essentially the sum of the prices of the services a customer has, and tenure "
        f"correlates with Total Charges at r = {coll['corr_tenure_total_charges']:.2f}. When attributes overlap this "
        "much, the model can spread their joint effect among them in many equivalent ways, so the SHAP value of one "
        "such attribute is not meaningful on its own. Taken alone, Monthly Charges would look like the strongest "
        f"attribute of all (mean |SHAP| {fi.loc['Monthly Charges', 'mean_abs_shap']:.2f}), but its contribution is "
        "largely cancelled by the opposite contributions of the individual services: the group of Monthly Charges "
        f"and the services together averages only {gi.loc[svc, 'mean_abs_shap']:.2f}. Because SHAP values add up "
        "exactly, the sum over a group of related attributes is a correct attribution for the group. We therefore "
        "report explanations for eight attribute groups. The model itself still uses all 19 attributes, and the "
        "per-attribute values are saved with the other result tables for reference.")
    top4 = imp.head(4)
    small = imp[imp.share_of_total < 0.01]
    R.p("{fig:shapbar} and {tab:shap} rank the groups by mean absolute SHAP value on the test set. "
        f"{join(top4.group)} together account for {pct(top4.share_of_total.sum(), 0)} of the total "
        "attribution. " +
        (f"{group_words(small.group).capitalize()} contribute less than 1% each, which agrees with the "
         "sensitive-attribute check in Section 4.8." if len(small) else ""))
    R.table("shap", "Global SHAP importance per attribute group (test set).",
            ["Rank", "Attribute group", "Attributes in the group", "Mean |SHAP|", "Share"],
            [[i + 1, r.group, members_text(r.members), f"{r.mean_abs_shap:.3f}", pct(r.share_of_total)]
             for i, r in enumerate(imp.itertuples())],
            widths_cm=[1.2, 4.0, 6.6, 2.2, 1.8], font_size=8.5, align="cllcc")
    R.figure(figs / "shap_importance.png", "shapbar", "Mean absolute SHAP value per attribute group (test set).", 12.5)

    sv = lambda g, s: seg_value(ctx, g, s)  # noqa: E731
    R.p("**Direction of the effects.** Mean |SHAP| shows how much the model relies on a group, not in which "
        "direction. {fig:segments} and {tab:shapdir} therefore show the average SHAP value of each group for the test "
        f"customers in each segment ({unit}); positive values push the predicted risk up and negative values pull it "
        f"down. The newest customers (0–6 months) receive the largest push towards churn ({sgn(sv('Tenure & total charges', '0-6 months'))}) "
        f"and customers with 49–72 months the largest push away ({sgn(sv('Tenure & total charges', '49-72 months'))}). "
        f"Month-to-month contracts raise the risk ({sgn(sv('Contract', 'Month-to-month'))}) and two-year contracts "
        f"lower it strongly ({sgn(sv('Contract', 'Two year'))}). Fibre-optic customers are pushed up "
        f"({sgn(sv(svc, 'Fiber optic'))}), while DSL customers ({sgn(sv(svc, 'DSL'))}) and customers without "
        f"internet ({sgn(sv(svc, 'No'))}) are pushed down. Having dependents lowers the risk "
        f"({sgn(sv('Partner & dependents', 'Yes'))}), and payment by electronic check "
        f"({sgn(sv('Payment method', 'Electronic check'))}) and paperless billing "
        f"({sgn(sv('Paperless billing', 'Yes'))}) raise it slightly. The gender and senior-citizen segments stay "
        f"within ±{ctx['shap_seg'][ctx['shap_seg'].group.isin(['Gender', 'Senior citizen'])].mean_shap.abs().max():.2f}.")
    R.figure(figs / "shap_by_segment.png", "segments",
             "Average SHAP value of each attribute group by customer segment (test set).", 12.5)
    seg = ctx["shap_seg"]
    dir_rows = []
    for g in imp.group:
        b = seg[seg.group == g]
        up_s = b[b.mean_shap > 0].sort_values("mean_shap", ascending=False)
        dn_s = b[b.mean_shap < 0].sort_values("mean_shap")
        fmt = lambda d: "; ".join(f"{dash(r.label)} ({sgn(r.mean_shap)})" for r in d.itertuples()) or "–"  # noqa: E731
        dir_rows.append([g, fmt(up_s), fmt(dn_s)])
    R.table("shapdir", f"Average SHAP value of each attribute group by customer segment (test set, {unit}).",
            ["Attribute group", "Segments pushed towards churn", "Segments pushed away from churn"], dir_rows,
            widths_cm=[3.6, 6.0, 6.2], font_size=8.5, align="lll")
    model_name = sel_name.split(" | ")[0]
    if model_name == "Logistic Regression":
        dep = ("{fig:dep} plots the contribution of tenure and total charges against tenure. It falls steadily as "
               "tenure grows: brand-new customers receive about +1 log-odds and nearly all customers with more than "
               "about three years receive a negative contribution. For the same tenure the points fan out, because "
               "Total Charges also depends on the size of the monthly bill.")
    else:
        dep = ("{fig:dep} shows that the contribution of tenure and total charges is largest in the first months and "
               "fades for long-standing customers.")
    R.p(dep + " These findings agree with the exploratory analysis in Section 4.2, which gives confidence that the "
        "model relies on sensible patterns rather than artefacts of the data.")
    R.figure(figs / "shap_dependence_tenure.png", "dep",
             "Contribution of tenure and total charges versus months of tenure (test set).", 11)
    prof = ctx["shap_profiles"]
    pa = prof[prof.profile.str.startswith("Profile A")]
    pb = prof[prof.profile.str.startswith("Profile B")]
    top_a = [f"{f.lower()} ({v})" for f, v, c in zip(pa.feature, pa.value, pa.contribution) if c > 0][:3]
    top_b = [f"{f.lower()} ({v})" for f, v, c in zip(pb.feature, pb.value, pb.contribution) if c < 0][:3]
    p_b = pb.churn_probability.iloc[0]
    R.p("**Local explanations.** {fig:local} explains two hypothetical customers. Profile A, a three-month "
        "month-to-month fibre customer paying by electronic check, receives a churn probability of "
        f"{pct(pa.churn_probability.iloc[0], 0)} ({pa.risk_label.iloc[0]} risk); its risk is raised mainly by "
        f"{join(top_a)}. Profile B, a five-year two-year-contract DSL customer paying by credit card, receives "
        f"{pct(p_b, 0) if p_b >= 0.01 else 'less than 1%'} ({pb.risk_label.iloc[0]} risk), pulled down mainly by "
        f"{join(top_b)}. Each explanation points to a concrete action for the retention team, such as offering "
        "Profile A a longer contract or automatic payment.")
    R.figure(figs / "shap_example_profiles.png", "local",
             "Local SHAP explanations for two hypothetical customers, per attribute group.", 16)
    R.p("These explanations describe the model, not causes. For example, fibre customers may churn more because of "
        "price or service quality; the model cannot tell which. Retention actions suggested by SHAP should be tested "
        "with a control group before being rolled out widely.")

    # 4.8 ------------------------------------------------------------------
    R.h2("4.8 Sensitive-Attribute Check")
    R.p("{tab:subgroups} breaks the test results down by Gender and Senior Citizen at the frozen threshold, and "
        "{tab:ablation} shows the cross-validated effect of removing these attributes from the selected variant.")
    sg = ctx["subgroups"]
    R.table("subgroups", "Test-set results by demographic group at the frozen threshold.",
            ["Group", "Customers", "Churn rate", "Flagged", "Precision", "Recall", "ROC-AUC", "Mean risk"],
            [[f"{r.attribute}: {r.group}", r.customers, pct(r.churn_rate, 0), r.flagged, pct(r.precision_at_threshold, 0),
              pct(r.recall_at_threshold, 0), f"{r.roc_auc:.3f}", pct(r.mean_predicted_risk, 0)] for r in sg.itertuples()],
            widths_cm=[3.6, 1.8, 1.8, 1.6, 1.8, 1.6, 1.8, 1.8], font_size=8.5, align="lccccccc")
    ab = ctx["ablation"]
    R.table("ablation", "Cross-validated effect of removing the demographic attributes (training folds).",
            ["Setting", "Recall@70%P", "PR-AUC", "ROC-AUC"],
            [[r.setting, f"{r.recall_at_floor_mean:.3f} ± {r.recall_at_floor_std:.3f}", f"{r.pr_auc_mean:.3f}",
              f"{r.roc_auc_mean:.3f}"] for r in ab.itertuples()], widths_cm=[6.5, 3.5, 2.5, 2.5], font_size=9,
            align="lccc")
    for para in sensitive_text(ctx):
        R.p(para)

    robustness_section(R, ctx)

    # 4.10 -----------------------------------------------------------------
    R.h2("4.10 Demo Application")
    R.p("The Streamlit application (app/streamlit_app.py) puts the model in the hands of the retention team. It has "
        "three tabs:")
    R.bullets([
        "**Score one customer.** The user starts from an example profile or enters contract, tenure, services, charges "
        "and demographics. Dependent fields stay consistent (for example, add-on services become 'No internet service' "
        "when there is no internet). The app shows the calibrated churn probability, the High / Medium / Low label, a "
        "chart of the attribute groups that raise or lower this customer's risk, and rule-based suggestions linked "
        "to the groups that raise it most.",
        "**Score a customer list.** The user uploads a CSV or Excel file; the app returns every customer's probability "
        "and label, sorted by risk, with counts per risk level and a download button for the call list. Below the "
        "list, a retention value estimate compares four plans (call the High-risk customers, High and Medium, "
        "everyone, or only customers with a positive expected value). Because the probabilities are calibrated, the "
        "sum of the called customers' probabilities is the expected number of churners reached; the cost per call, "
        "the share of churners an offer keeps and the extra months a kept customer stays are assumptions the user "
        "sets, not results of this project.",
        "**About the model.** The selected model, its test metrics with confidence intervals, the cross-validation "
        "table and the global SHAP chart.",
    ])
    shots = [("app1", "app_profile_a.png", "Demo: result for hypothetical Profile A (score, risk label, suggested "
                                           "actions and grouped SHAP factors).", 15.5)]
    wi = ctx.get("whatif")
    if wi and (ctx["assets"] / "app_whatif.png").exists():
        R.p("Because every input can be changed, the team can ask what-if questions. Moving Profile A to a two-year "
            f"contract with automatic card payment lowers its churn probability from {pct(wi['before'], 0)} "
            f"({wi['before_label']}) to {pct(wi['after'], 0)} ({wi['after_label']}) ({{fig:app3}}); the remaining "
            "suggestion is the early-life check-in call, because the short tenure still raises the risk.")
        shots.append(("app3", "app_whatif.png", "Demo: the same customer on a two-year contract with automatic card "
                                                "payment.", 15.5))
    shots.append(("app2", "app_batch.png", "Demo: scoring a list of eight hypothetical customers, sorted by risk.", 15.5))
    shots.append(("app4", "app_value.png", "Demo: retention value estimate for the same list with the default "
                                           "assumptions ($20 per call, 30% of churners kept, 12 extra months).", 15.5))
    for key, fname, cap, w in shots:
        path = ctx["assets"] / fname
        if path.exists():
            R.figure(path, key, cap, w)
    R.p("The app loads the saved model once and scores a customer in well under a second. An uploaded file must "
        "contain the 19 attribute columns (app/sample_customers.csv is a ready-made example). Column names and values "
        "are matched ignoring upper and lower case; unknown categories, missing numbers and unreadable files produce a "
        "message that names the rows to fix instead of an error; an empty Total Charges is estimated as tenure × "
        "monthly charges; values outside the training range and impossible service combinations are scored with a "
        "warning. This logic lives in src/scoring.py and is covered by the automated tests (Section 6.2). A public "
        f"copy runs on Streamlit Community Cloud ({APP_URL}).")

    # 4.11 -----------------------------------------------------------------
    R.h2("4.11 Assessment of the Success Criteria")
    rows = criteria(ctx)
    R.table("criteria", "Success criteria from Section 3.7 and whether they were met.",
            ["Criterion", "Result", "Met?"], rows, widths_cm=[5.6, 8.2, 2.2], font_size=8.5, align="llc")
    R.p(criteria_text(ctx, rows))


# ---------------------------------------------------------------------------
# Chapter 5
# ---------------------------------------------------------------------------
def chapter5(R, ctx):
    R.set_chapter(5)
    tr, t = ctx["test"], ctx["test"]["test"]
    imp = ctx["shap_imp"]
    g = ctx["gains"].set_index("top_share_contacted")
    up, down = shap_directions(ctx, n=4)
    tv = tuned(ctx)
    piv = tv.pivot(index="model", columns="strategy_key", values="recall_at_floor_mean")
    orig_ge_smote = int((piv["none"] >= piv["smote"]).sum())
    best_models = tv.groupby("model")["recall_at_floor_mean"].max().sort_values(ascending=False)
    R.h1("Chapter 5  Conclusion and Suggestions")
    R.h2("5.1 Conclusions")
    R.p("This project applied the full KDD process to the IBM Telco Customer Churn data to support a retention team's "
        "decision about whom to contact. The answers to the research questions are:")
    R.bullets([
        f"**RQ1 – Best model.** Under the business rule of recall at a 70% precision floor, the best cross-validated "
        f"variant was {short(tr['top_cv_variant'])} ({pct(tr['cv_recall_at_floor_top'])} of churners caught), followed "
        f"closely by the best variants of {join(best_models.index[1:4])}. Training on the original class distribution "
        f"worked as well as or better than SMOTE-NC for {orig_ge_smote} of the 6 models; resampling and class weights "
        "shifted the scores but did not improve the ranking.",
        "**RQ2 – Beating the baselines.** Every tuned model beat the dummy baseline by a wide margin (the dummy never "
        "reaches 70% precision). " +
        (f"No model beat the plain Logistic Regression benchmark by more than the frozen margin of "
         f"{tr['margin'] * 100:.1f} points (best gain {tr['gain_top_vs_lr'] * 100:+.1f} points). "
         if not tr["top_beats_lr_by_margin"] else
         f"The best model beat Logistic Regression by {tr['gain_top_vs_lr'] * 100:+.1f} points, more than the margin. ") +
        f"By the frozen rule we selected {short(tr['selected_variant'])}. On the test set it reached precision "
        f"{pct(t['precision_at_threshold'])} and recall {pct(t['recall_at_threshold'])} at the frozen threshold, "
        f"ROC-AUC {t['roc_auc']:.3f} and PR-AUC {t['pr_auc']:.3f}.",
        f"**RQ3 – Drivers of risk.** Grouped SHAP values show that {group_words(imp.group.head(4))} drive the "
        f"predictions most ({pct(imp.share_of_total.head(4).sum(), 0)} of the total attribution). The model raises "
        f"the risk for customers with {join(segment_text(r.group, r.label) for r in up.itertuples())}, and lowers it "
        f"for customers with {join(segment_text(r.group, r.label) for r in down.itertuples())}. Gender and senior-citizen status "
        "contribute almost nothing.",
    ])
    R.p("All four objectives were achieved in the sense that each deliverable exists and works: a leakage-free "
        "pipeline (O1), a fair comparison of 17 variants in a single results table (O2), an honest evaluation against "
        "the frozen criteria (O3) and SHAP explanations served in a working demo (O4). " +
        ("The quantitative part of O3, beating Logistic Regression by the frozen margin, was not met. This is a "
         "finding rather than a failure: it tells the company that a simple, transparent and cheap-to-run model is "
         "sufficient for this data, and that further gains must come from better data rather than more complex "
         "algorithms." if not tr["top_beats_lr_by_margin"] else ""))
    R.h2("5.2 Recommendations for the Retention Team")
    R.bullets([
        f"**Use the High-risk list as the call list.** It covers about {pct(t['flagged'] / t['customers'], 0)} of "
        f"customers, and on the test set {pct(t['precision_at_threshold'], 0)} of them were real churners. If capacity "
        f"is fixed instead, work down the ranked list: the riskiest 20% of customers contain about "
        f"{pct(g.loc[0.2, 'share_of_churners_reached'], 0)} of all churners.",
        "**Target the levers the model shows.** Offer incentives to move new month-to-month customers to one- or "
        "two-year contracts; bundle Tech Support and Online Security for fibre customers; encourage automatic payment "
        "instead of electronic checks.",
        "**Focus on the first year.** More than half of customers in their first six months churned, so an onboarding "
        "programme for new customers is likely to pay off.",
        "**Measure the effect of offers.** Keep a random control group among flagged customers to learn which offers "
        "actually prevent churn, since SHAP shows association rather than cause.",
        "**Monitor and retrain.** Track the precision of each call list. If it falls clearly below 70%, recalibrate or "
        "retrain the model on recent data, and keep checking results per customer group.",
    ])
    R.h2("5.3 Limitations")
    R.bullets([
        "The data is IBM sample data for a fictional company covering one region and one quarter; results may not "
        "transfer to real customers.",
        "The snapshot has no time dimension and was taken after some customers had left, so the model classifies "
        "customers in this snapshot rather than forecasting the next quarter.",
        "Costs are represented only through the 70% precision floor; real offer costs and customer value were not "
        "available. The demo's retention value estimate (Section 4.10) shows how they would enter, but its money "
        "figures rest on assumptions the user sets.",
        f"The test set contains only {t['churners']} churners, so test metrics have wide confidence intervals.",
        "Hyperparameters were tuned and the model was selected on the same five folds, so cross-validation scores of "
        "the top variants are slightly optimistic; the untouched test set guards against this" +
        (f", and nested cross-validation puts the optimism at about {ctx['robust']['mean_optimism'] * 100:.1f} points "
         "(Section 4.9). The robustness checks were added after the test evaluation, so they confirm the selection "
         "but were not part of the frozen plan." if ctx.get("robust") else "."),
        "SMOTE-NC chooses each categorical value of a synthetic customer independently, which can create inconsistent "
        "customers (for example no internet service but online backup).",
    ])
    R.h2("5.4 Suggestions for Future Work")
    R.bullets([
        "Use real, time-stamped customer data (usage, complaints, support tickets, satisfaction) and predict churn in "
        "the next period instead of classifying a snapshot.",
        "Replace the fixed precision floor with a cost-sensitive threshold based on real offer costs and customer "
        "lifetime value.",
        "Model uplift (who can be persuaded by an offer) rather than risk alone, and evaluate offers with A/B tests.",
        "Plan nested or repeated cross-validation from the start (Section 4.9 ran it only as a later check), and try "
        "models designed for categorical data such as CatBoost.",
        "Drop Gender in the next version (it adds no predictive value) and keep monitoring performance across groups.",
        "Deploy the demo with authentication and logging, and schedule regular recalibration.",
    ])
