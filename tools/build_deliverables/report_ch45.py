"""
Executive summary, Chapter 4 (Implementation and Evaluation) and Chapter 5 (Conclusion and Suggestions).

All numbers come from the pipeline outputs in ctx. Figure, table and equation numbers are written as
{fig:key} / {tab:key} / {eq:key} tokens and resolved by Report.save(), so forward references work.
The text is written so that it stays correct whichever variant the frozen rule selects.
"""
import re

from report_ch123 import V1

APP_URL = "https://data-mining-5nwk32brrcqkszgktqe3ww.streamlit.app/"
REPO_URL = "https://github.com/Wira42069/Data-Mining"
MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "KNN", "XGBoost"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def money(v):
    """Whole dollars with a proper minus sign, e.g. -$10,635."""
    return f"{'−' if v < 0 else ''}${abs(v):,.0f}"


def value_extends(ctx):
    """True if, with the default demo assumptions, adding the Medium tier raises the expected value."""
    wi = ctx.get("whatif") or {}
    vp = {v["plan"]: v["net_value_per_1000"] for v in wi.get("value_plans", [])}
    return bool(vp) and vp["High and Medium risk"] > vp["High risk only (call list)"]


def robust_lead(ctx):
    """Largest score lead over the selected model that stage 07 found (nested CV or the larger search).

    Returns (model, lead, source) or None if no model came out ahead of the selected one."""
    rb = ctx.get("robust")
    if not rb:
        return None
    leads = []
    if rb["nested_best_other_minus_lr"] > 0 and is_lr(ctx["test"]["selected_variant"]):
        leads.append((rb["nested_best_other_model"], rb["nested_best_other_minus_lr"], "nested"))
    budget = ctx.get("robust_budget")
    if budget is not None:
        sel_cv = cv_row(ctx, ctx["test"]["selected_variant"]).recall_at_floor_mean
        big = budget[budget.n_iter == budget.n_iter.max()]
        best = big.loc[big.recall_at_floor_mean.idxmax()]
        if best.recall_at_floor_mean > sel_cv:
            leads.append((best.variant.split(" | ")[0], best.recall_at_floor_mean - sel_cv, "budget"))
    return max(leads, key=lambda x: x[1]) if leads else None


def join(items):
    items = list(items)
    if not items:
        return ""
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


def pval(p):
    if p != p:  # NaN
        return "n/a"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def p_eq(p):
    """'p = 0.123' or 'p < 0.001' for running text."""
    s = pval(p)
    return f"p {s}" if s.startswith("<") else f"p = {s}"


def ci_text(lo, hi, d=0):
    return f"{pct(lo, d)}–{pct(hi, d)}"


def dash(text):
    """En dash in number ranges only ('0-6 months' -> '0–6 months', 'Month-to-month' unchanged)."""
    return re.sub(r"(\d)-(\d)", r"\1–\2", str(text))


def sgn(x, d=2):
    """Signed number with a true minus sign, e.g. +0.42 / −0.92."""
    return f"{x:+.{d}f}".replace("-", "−")


# Plain-language names of the SHAP attribute groups (config.FEATURE_GROUPS in the project).
GROUP_WORDS = {
    "Tenure & total charges": "tenure",
    "Services": "the services a customer has",
    "Contract": "the contract type",
    "Partner & dependents": "having a partner or dependents",
    "Payment method": "the payment method",
    "Paperless billing": "paperless billing",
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
    if group == "Services":
        return {"Fiber optic internet": "fibre-optic internet", "no internet": "no internet service"}.get(lab, lab)
    if group == "Payment method":
        return "payment by " + lab.lower()
    if group == "Paperless billing":
        return "paperless billing" if lab == "paperless" else "a paper bill"
    if group == "Partner & dependents":
        return "dependents" if lab == "has dependents" else "no dependents"
    return lab


def seg_value(ctx, group, segment):
    s = ctx["shap_seg"]
    hit = s[(s.group == group) & (s.segment == segment)]
    return float(hit.mean_shap.iloc[0]) if len(hit) else float("nan")


def shap_directions(ctx, n=4, min_abs=0.05):
    """Strongest raising / lowering segment of each group, ranked across groups (mean group SHAP, test set)."""
    seg = ctx["shap_seg"]
    up = seg.loc[seg.groupby("group").mean_shap.idxmax()]
    down = seg.loc[seg.groupby("group").mean_shap.idxmin()]
    up = up[up.mean_shap >= min_abs].sort_values("mean_shap", ascending=False).head(n)
    down = down[down.mean_shap <= -min_abs].sort_values("mean_shap").head(n)
    return up, down


def coef_label(row):
    """'Contract = Two year' from an encoded column name such as 'Contract_Two year'."""
    name = re.sub(r"^[a-z_]+__", "", str(row.encoded_feature))
    attr = str(row.attribute)
    if name == attr:
        return f"{attr} (per SD)"
    if name.startswith(attr + "_"):
        return f"{attr} = {name[len(attr) + 1:]}"
    return name


# ---------------------------------------------------------------------------
# derived statements used in several places
# ---------------------------------------------------------------------------
def comparison_sentence(ctx):
    tr = ctx["test"]
    top, gain, margin = tr["top_cv_variant"], tr["gain_top_vs_lr"], tr["margin"]
    if tr["top_beats_lr_by_margin"]:
        return (f"The best cross-validated variant that met the AUC targets, {short(top)}, caught "
                f"{pct(tr['cv_recall_at_floor_top'])} of churners at the floor, {gain * 100:+.1f} points above the "
                f"plain Logistic Regression benchmark and more than the frozen margin of {margin * 100:.0f} points.")
    if is_lr(top):
        return (f"The best cross-validated variant was itself a tuned Logistic Regression ({short(top)}, "
                f"{pct(tr['cv_recall_at_floor_top'])} of churners caught), only {gain * 100:+.1f} points above the "
                "untuned benchmark; none of the more complex models did better.")
    return (f"The best cross-validated variant that met the AUC targets, {short(top)}, caught "
            f"{pct(tr['cv_recall_at_floor_top'])} of churners at the floor, only {gain * 100:+.1f} points more than a "
            f"plain Logistic Regression benchmark. That gain is smaller than the frozen margin of {margin * 100:.0f} "
            "points, so no complex model clearly beat the simple benchmark.")


def choice_sentence(ctx):
    tr = ctx["test"]
    if tr["selected_variant"] == tr["top_cv_variant"]:
        return f"Following the frozen selection rule, we chose {short(tr['selected_variant'])} as the final model."
    return (f"Following the frozen selection rule, we chose {short(tr['selected_variant'])}: it scores within the margin "
            "of the top variant and is easier to explain.")


def precision_phrase(ctx):
    t, ci, floor = ctx["test"]["test"], ctx["test"]["test_ci95"], ctx["floor"]
    prec, (lo, hi) = t["precision_at_threshold"], ci["precision_at_threshold"]
    if abs(prec - floor) <= 0.03:
        return f"close to the {floor:.0%} target that was fixed on training data"
    if prec > floor:
        return f"above the {floor:.0%} target that was fixed on training data"
    extra = f", although its 95% CI ({ci_text(lo, hi)}) still includes {floor:.0%}" if lo <= floor else ""
    return f"below the {floor:.0%} target that was fixed on training data{extra}"


def subgroup_findings(ctx):
    """Significant subgroup differences (p < 0.05) as readable phrases."""
    st = ctx["subgroup_tests"]
    sig = st[st.p_value < 0.05]
    return [f"{r.metric} by {r.attribute} ({r.comparison}: {pct(r.rate_a, 0)} vs {pct(r.rate_b, 0)}, {p_eq(r.p_value)})"
            for r in sig.itertuples()]


def criteria(ctx):
    tr, t = ctx["test"], ctx["test"]["test"]
    dummy = cv_row(ctx, "Dummy (stratified)")
    rows = []

    beats_dummy = tr["cv_recall_at_floor_top"] > dummy.recall_at_floor_mean
    beats_lr = tr["gain_top_vs_lr"] > 0
    rows.append([
        "1. The best model beats the dummy baseline and the LR benchmark on recall at the floor",
        f"Best qualifying variant {tr['cv_recall_at_floor_top']:.3f}; dummy {dummy.recall_at_floor_mean:.3f}; "
        f"LR benchmark {tr['lr_benchmark_cv_recall_at_floor']:.3f}",
        "Yes" if beats_dummy and beats_lr else ("Partly" if beats_dummy else "No")])

    by_margin = tr["top_beats_lr_by_margin"] and tr["top_beats_lr_by_fold_std"]
    rows.append([
        "2. The gain over the LR benchmark exceeds the frozen margin and the fold-to-fold SD",
        f"Gain {tr['gain_top_vs_lr']:+.3f} against a margin of {tr['margin']:.3f}; paired gain "
        f"{tr['paired_top_minus_lr_mean']:+.3f} (SD {tr['paired_top_minus_lr_std']:.3f}), ahead in "
        f"{tr['paired_top_wins_folds']} of 5 folds",
        "Yes" if by_margin else ("Partly" if tr["top_beats_lr_by_margin"] else "No")])

    roc, pr = tr["selected_cv_roc_auc"], tr["selected_cv_pr_auc"]
    gaps = []
    if round(roc, 3) < tr["roc_auc_target"]:
        gaps.append(f"ROC-AUC by {tr['roc_auc_target'] - round(roc, 3):.3f}")
    if round(pr, 3) < tr["pr_auc_target"]:
        gaps.append(f"PR-AUC by {tr['pr_auc_target'] - round(pr, 3):.3f}")
    test_miss = round(t["roc_auc"], 3) < tr["roc_auc_target"] or round(t["pr_auc"], 3) < tr["pr_auc_target"]
    rows.append([
        "3. The selected model meets the ROC-AUC and PR-AUC targets",
        f"CV ROC-AUC {roc:.3f} (target ≥ {tr['roc_auc_target']:.3f}); CV PR-AUC {pr:.3f} (target ≥ "
        f"{tr['pr_auc_target']:.3f}); test ROC-AUC {t['roc_auc']:.3f}, PR-AUC {t['pr_auc']:.3f}"
        + ("; the test values are below the targets" if test_miss else ""),
        ("In CV only" if test_miss else "Yes") if not gaps else "Missed " + " and ".join(gaps)])

    rows.append([
        "4. Test results are reported with 95% bootstrap confidence intervals",
        f"{ctx['n_boot']:,} resamples of the {t['customers']:,} test customers ({{tab:test}}), plus calibration "
        "metrics and a Hanley–McNeil test", "Yes"])
    imp = ctx["shap_imp"]
    rows.append([
        "5. SHAP identifies the attributes that drive the predictions",
        f"Global, per-segment and local explanations; strongest attribute groups: {join(imp.group.head(3))}", "Yes"])
    demo_ok = (ctx["assets"] / "app_profile_a.png").exists()
    rows.append([
        "6. The demo runs and shows a calibrated risk score with its main factors",
        "Streamlit app tested with the example profiles and a customer list ({fig:app1}, {fig:app2}); automated "
        "tests of its input checks" if demo_ok else "Streamlit app", "Yes" if demo_ok else "Not checked"])
    return rows


def criteria_text(ctx, rows):
    met = sum(r[2] == "Yes" for r in rows)
    tr = ctx["test"]
    text = f"{met} of the {len(rows)} criteria were met. "
    if not tr["top_beats_lr_by_margin"]:
        text += ("The criterion that was clearly not met is the central performance claim: no model beat plain "
                 "Logistic Regression by the frozen margin. We report this as a finding rather than hiding it. "
                 "Freezing the margin before tuning is what makes the statement credible: otherwise the best of 17 "
                 "tuned variants could have been declared a winner on a gain that is mostly noise. ")
    elif not tr["top_beats_lr_by_fold_std"]:
        text += ("The gain over the benchmark exceeds the frozen margin but not the fold-to-fold SD of the main "
                 "metric, so criterion 2 is only partly met: the improvement is real on average but small compared "
                 "with how much one fold differs from another. ")
    if rows[2][2] == "In CV only":
        t = tr["test"]
        text += (f"Criterion 3 is met in cross-validation, where it was defined, but not on the test set: test ROC-AUC "
                 f"{t['roc_auc']:.3f} and PR-AUC {t['pr_auc']:.3f} are below the targets of {tr['roc_auc_target']:.3f} "
                 f"and {tr['pr_auc_target']:.3f}. The ROC-AUC shortfall is not statistically significant (Section 4.6), "
                 "but the test set gives no support for the claim that the model matches the benchmark's AUCs on new "
                 "customers. ")
    elif rows[2][2] != "Yes":
        text += ("The AUC targets were set to the benchmark's own scores, so a model can miss them in the third "
                 "decimal; such a shortfall is far smaller than the fold-to-fold SD of the AUCs (about 0.01–0.02). ")
    return text.strip()


# ---------------------------------------------------------------------------
# Executive summary
# ---------------------------------------------------------------------------
def executive_summary(ctx):
    tr, t, ci = ctx["test"], ctx["test"]["test"], ctx["test"]["test_ci95"]
    imp = ctx["shap_imp"]
    cal = tr["test_calibration"]
    return [
        f"A fictional telecom company lost {ctx['churned']:,} of its {ctx['rows']:,} customers "
        f"({pct(ctx['churn_rate'])}) in one quarter. Its retention team can contact only some customers, so it needs "
        "to know who is most likely to leave. Using the IBM Telco Customer Churn sample data and the full KDD process, "
        f"we built and compared classification models that rank customers by churn risk from {ctx['n_features']} "
        "attributes of their contract, services, billing and household; gender and age group are deliberately not "
        "used.",
        f"Every model was judged by the same business rule, frozen before tuning: rank customers by risk and flag them "
        f"while at least {ctx['floor']:.0%} of flagged customers really churn, then catch as many churners as possible "
        f"(recall at a {ctx['floor']:.0%} precision floor). We tuned 17 variants (six classifiers × three ways of "
        "handling class imbalance) on the same five cross-validation folds. " + comparison_sentence(ctx) + " " +
        choice_sentence(ctx) +
        ((f" A later check with nested cross-validation put {ctx['robust']['nested_best_other_model']} "
          f"{ctx['robust']['nested_best_other_minus_lr'] * 100:.1f} points ahead, within the fold-to-fold variation, so "
          "the simple model is a defensible choice rather than a clear winner.")
         if ctx.get("robust") and is_lr(tr["selected_variant"])
         and ctx["robust"]["nested_best_other_minus_lr"] > ctx["robust"]["margin"] else ""),
        f"On {t['customers']:,} held-out test customers, the frozen high-risk threshold flagged {t['flagged']} "
        f"customers; {t['true_positives']} of them churned (precision {pct(t['precision_at_threshold'])}, 95% CI "
        f"{ci_text(*ci['precision_at_threshold'])}), which is {pct(t['recall_at_threshold'])} of all {t['churners']} "
        f"test churners (95% CI {ci_text(*ci['recall_at_threshold'])}). The best point on the test precision–recall "
        f"curve with at least {ctx['floor']:.0%} precision reaches a recall of {pct(t['recall_at_floor'])}. ROC-AUC "
        f"was {t['roc_auc']:.3f} and PR-AUC {t['pr_auc']:.3f}, and the probabilities are well calibrated (Brier "
        f"score {cal['brier']:.3f}, calibration slope {cal['slope']:.2f})."
        + (f" These test scores are below the cross-validation estimates and below the frozen AUC targets (ROC-AUC "
           f"target {tr['roc_auc_target']:.3f}, PR-AUC target {tr['pr_auc_target']:.3f}); the ROC-AUC shortfall is not "
           "statistically significant, but the test set does not confirm that the model reaches those targets."
           if round(t["roc_auc"], 3) < tr["roc_auc_target"] or round(t["pr_auc"], 3) < tr["pr_auc_target"] else ""),
        f"SHAP shows that {group_words(imp.group.head(4))} drive the risk scores most. The model flags men and women, "
        "and senior and younger customers, with no statistically significant difference in precision or recall. A "
        "Streamlit demo turns the model into a tool that scores a customer or a customer list, explains each score "
        "and suggests retention actions. We recommend starting from the High-risk list as the quarterly call list, "
        "extending it only if the team's real costs show that Medium-risk calls pay off, focusing offers on new "
        "month-to-month customers, and measuring the effect of offers with a control group.",
        "The pipeline was run twice: a code review after the first run found bugs that affected every model, so all "
        "stages were re-run (Section 3.13). Both results are reported, and the reuse of the test set is stated "
        "openly.",
    ]


# ---------------------------------------------------------------------------
# Chapter 4
# ---------------------------------------------------------------------------
def robustness_section(R, ctx):
    """4.9: stage 07 checks (training data only)."""
    rb = ctx.get("robust")
    if not rb:
        return
    nested, proc, budget, feat = ctx["robust_nested"], ctx["robust_proc"], ctx["robust_budget"], ctx["robust_feat"]
    margin = rb["margin"]
    sel_name = ctx["test"]["selected_variant"]
    R.h2("4.9 Robustness Checks")
    R.p("The comparison in Section 4.4 has two weaknesses: every variant was tuned and scored on the same five folds, "
        "which flatters the top variants, and the search budget was limited. Stage 07 checks both, and tests the "
        "attribute decisions of Section 3.3 on the selected model. It reads only the training set and does not "
        "change the selection, the final model or its test result.")

    # Nested CV ------------------------------------------------------------
    lr = nested.set_index("model").loc["Logistic Regression"]
    others = nested[nested.model != "Logistic Regression"]
    beats = others[others.nested_mean - lr.nested_mean > margin]
    worst = nested.loc[nested.optimism.idxmax()]
    R.p(f"**Nested cross-validation.** For each model, an inner {rb['inner_folds']}-fold search tuned all of its "
        f"imbalance strategies ({rb['inner_iter']} candidates each) inside every outer training fold and kept the best "
        "strategy and settings; these were scored on the held-out outer fold, which the search never saw "
        f"({{tab:nested}}, {{fig:nested}}). The gap between the stage 03 score and the nested score is the optimism of "
        f"tuning and scoring on the same folds. It averaged {rb['mean_optimism'] * 100:+.1f} points, with the largest "
        f"gap for {worst.model} ({worst.optimism * 100:+.1f} points). "
        + (f"Under nested CV, {rb['nested_top_model']} scored highest ({pct(nested.iloc[0].nested_mean)}). "
           if rb["nested_top_model"] != "Logistic Regression" else
           f"Logistic Regression is on top under nested CV ({pct(lr.nested_mean)}). ")
        + (f"No model beat Logistic Regression ({pct(lr.nested_mean)}) by more than the frozen margin of "
           f"{margin * 100:.0f} points; the closest, {rb['nested_best_other_model']}, differs by "
           f"{rb['nested_best_other_minus_lr'] * 100:+.1f} points."
           if beats.empty else
           (f"With fresh outer folds, {rb['nested_best_other_model']} beat Logistic Regression "
            f"({pct(lr.nested_mean)}) by {rb['nested_best_other_minus_lr'] * 100:.1f} points, more than the frozen "
            f"margin of {margin * 100:.0f} points. " if len(beats) == 1 else
            f"With fresh outer folds, {join(beats.model)} beat Logistic Regression ({pct(lr.nested_mean)}) by more "
            f"than the frozen margin of {margin * 100:.0f} points. ") +
           f"Part of Logistic Regression's lead in Section 4.4 "
           f"therefore came from tuning and scoring on the same folds: its stage 03 score was "
           f"{lr.optimism * 100:+.1f} points optimistic, against "
           f"{nested.set_index('model').loc[rb['nested_best_other_model']].optimism * 100:+.1f} points for "
           f"{rb['nested_best_other_model']}.")
        + f" The fold-to-fold SD of the nested scores is {nested.nested_std.min() * 100:.0f} to "
          f"{nested.nested_std.max() * 100:.0f} points, so small differences between models are not reliable"
        + (f"; the nested result is a warning that {rb['nested_best_other_model']} may be slightly better, not proof "
           "of it." if not beats.empty else "."))
    R.table("nested", "Stage 03 cross-validation versus nested cross-validation (recall at the precision floor, mean ± "
            "SD over 5 outer folds; strategies chosen by the inner search in each outer fold).",
            ["Model", "Stage 03 CV (best variant)", "Nested CV", "Optimism", "PR-AUC", "ROC-AUC", "Strategies chosen"],
            [[r.model, f"{r.flat_cv_mean:.3f} ± {r.flat_cv_std:.3f}", f"{r.nested_mean:.3f} ± {r.nested_std:.3f}",
              f"{r.optimism * 100:+.1f} pts", f"{r.nested_pr_auc:.3f}", f"{r.nested_roc_auc:.3f}",
              r.strategies_chosen] for r in nested.itertuples()],
            widths_cm=[2.8, 2.6, 2.4, 1.7, 1.5, 1.5, 3.5], font_size=7.5, align="lcccccl")
    fig = ctx["figs"] / "robust_nested_vs_flat.png"
    if fig.exists():
        R.figure(fig, "nested", "Stage 03 scores (open circles) and nested scores (filled) for each model; bars show "
                 "±1 SD over the five folds.", 14.0)
    choices = rb["procedure_choices"]
    gain_proc = rb["procedure_mean"] - rb["procedure_lr_mean"]
    R.p("**Auditing the selection procedure.** In each outer fold the frozen selection rule (AUC filter, margin, "
        "interpretability order) was applied to the inner scores, and the model it chose was scored on the outer "
        f"fold ({{tab:procedure}}). The rule picked {join(f'{m} ({n} of 5 folds)' for m, n in choices.items())} and "
        f"reached {pct(rb['procedure_mean'])} (SD {rb['procedure_std'] * 100:.1f} points), against "
        f"{pct(rb['procedure_lr_mean'])} for always using Logistic Regression. "
        + ("The rule therefore performs as well as the simple model while keeping the option of a better one."
           if abs(gain_proc) <= margin else
           ("The rule gains more than the frozen margin over always using Logistic Regression."
            if gain_proc > margin else
            "The rule loses more than the frozen margin against always using Logistic Regression, a reason to "
            "revisit it in future work.")))
    R.table("procedure", "The frozen selection rule applied inside each outer fold (recall at the precision floor).",
            ["Outer fold", "Model chosen", "Strategy", "Inner score", "Outer score", "LR outer score"],
            [[int(r.fold), r.chosen_model, r.chosen_strategy, f"{r.chosen_inner_score:.3f}",
              f"{r.chosen_outer_score:.3f}", f"{r.lr_outer_score:.3f}"] for r in proc.itertuples()],
            widths_cm=[1.8, 3.6, 2.8, 2.4, 2.4, 2.6], font_size=8.5, align="cllccc")

    # Search budget ---------------------------------------------------------
    rows, gains = [], []
    for variant, block in budget.groupby("variant", sort=False):
        small, big = block.sort_values("n_iter").iloc[0], block.sort_values("n_iter").iloc[-1]
        gains.append((variant, big.recall_at_floor_mean - small.recall_at_floor_mean, big.recall_at_floor_mean))
        rows.append([short(variant), f"{int(small.n_iter)}: {small.recall_at_floor_mean:.3f} ± "
                     f"{small.recall_at_floor_std:.3f}",
                     f"{big.recall_at_floor_mean:.3f} ± {big.recall_at_floor_std:.3f}",
                     f"{(big.recall_at_floor_mean - small.recall_at_floor_mean) * 100:+.1f} pts"])
    n_big = int(budget.n_iter.max())
    sel_cv = cv_row(ctx, sel_name).recall_at_floor_mean
    still_behind = all(score - sel_cv <= margin for _, _, score in gains)
    ahead = [(v, s) for v, _, s in gains if s > sel_cv]
    big_gain = [v for v, g, _ in gains if g > margin]
    R.p(f"**Search budget.** The tree ensembles have the largest search spaces, so three of their variants were "
        f"re-tuned with {n_big} candidates (the first candidates are the same ones stage 03 tried) "
        f"({{tab:budget}}). The extra search changed their scores by "
        f"{join(f'{g * 100:+.1f} points ({short(v)})' for v, g, _ in gains)}. "
        + ((f"None of them beats the selected model ({sel_cv:.3f}) by the frozen margin, so the selection is not an "
            "artefact of a small search." if not ahead else
            f"With the larger search {join(f'{short(v)} ({s:.3f})' for v, s in ahead)} moved ahead of the selected "
            f"model ({sel_cv:.3f}) but stayed within the frozen margin, so the rule would still choose "
            f"{short(sel_name)} as the easier model to explain."
            + (f" Gains of more than {margin * 100:.0f} points from extra search do show that the stage 03 budget "
               f"was too small for {join(sorted({v.split(' | ')[0] for v in big_gain}))}, whose stage 03 scores "
               "understate it." if big_gain else ""))
           if still_behind else
           "With the larger search at least one of them beats the selected model by more than the frozen margin, so "
           "the comparison was limited by the search budget."))
    R.table("budget", "Effect of a larger random search (recall at the precision floor, 5-fold CV).",
            ["Variant", "Stage 03 (candidates: score)", f"{n_big} candidates", "Change"], rows,
            widths_cm=[5.6, 4.0, 3.2, 2.2], font_size=9, align="lccc")

    # Attribute checks ----------------------------------------------------------
    base = feat.iloc[0]
    rest = feat.iloc[1:]
    mx = rb["feature_checks_max_abs_paired_diff"]
    R.p("**Attribute checks.** The selected variant was re-tuned with Monthly Charges added back and without Total "
        "Charges" + (", and with an L2 penalty only" if (rest.setting == "L2 penalty only").any() else "") +
        f" ({{tab:featchecks}}). Compared fold by fold with the selected model, these changes moved recall at the "
        f"floor by at most {mx * 100:.1f} points on average. "
        + ("Leaving Monthly Charges out therefore costs nothing, and the model does not depend on any single charge "
           "column." if mx <= margin else
           "At least one change moves the score by more than the frozen margin; see the table for which."))
    R.table("featchecks", "Attribute checks on the selected variant (5-fold CV on the training set; the difference is "
            "paired by fold against the selected model).",
            ["Setting", "Attributes", "Recall at floor", "PR-AUC", "ROC-AUC", "Diff. vs selected"],
            [[f"Selected model ({short(sel_name)})", int(base.attributes),
              f"{base.recall_at_floor_mean:.3f} ± {base.recall_at_floor_std:.3f}", f"{base.pr_auc_mean:.3f}",
              f"{base.roc_auc_mean:.3f}", "—"]] +
            [[r.setting, int(r.attributes), f"{r.recall_at_floor_mean:.3f} ± {r.recall_at_floor_std:.3f}",
              f"{r.pr_auc_mean:.3f}", f"{r.roc_auc_mean:.3f}",
              f"{r.paired_diff_mean * 100:+.1f} ± {r.paired_diff_std * 100:.1f} pts"] for r in rest.itertuples()],
            widths_cm=[5.0, 1.8, 2.8, 1.6, 1.6, 3.2], font_size=8.5, align="lccccc")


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
    R.p("The project is implemented in Python as a small package (src/) and eight numbered scripts (scripts/), "
        "listed in {tab:stages}. Shared settings such as column lists, the random seed, search budgets and file "
        "locations live in one configuration module, so every script uses the same values. The core of the "
        "implementation is the model pipeline, which chains scaling, the optional SMOTE-NC step, encoding and the "
        "classifier so that cross-validation refits all of them on each training fold (simplified from "
        "src/models.py):")
    R.code('''
def build_pipeline(model_name, strategy, scale_pos_weight=1.0):
    steps = [("scale_num", build_numeric_scaler())]      # standardise the numeric attributes
    if strategy == "smote":                               # synthetic churners, training folds only
        steps.append(("smote", SMOTENC(categorical_features=CATEGORICAL_FEATURES,
                                       random_state=42)))
    steps.append(("prep", build_cat_encoder()))           # one-hot encode the categories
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
    R.p(f"Each variant is tuned with RandomizedSearchCV ({min(ctx['n_iter'].values())}–{max(ctx['n_iter'].values())} "
        f"candidates × 5 folds, {{tab:search}}), scored with all six metrics and refitted on the main metric. On a "
        f"laptop with little free memory, running one search at a time, the 17 searches took about {search_min:.0f} "
        "minutes. Each finished variant is cached on disk, so an interrupted run resumes where it stopped, and if a "
        "worker process runs out of memory the variant is retried in a single process. The selected model is stored "
        "as a single ChurnRiskModel object holding the fitted pipeline, the Platt calibrator, the risk thresholds and "
        "the list of attributes it uses; the SHAP stage and the demo both load this object. The selection rule lives "
        f"in src/selection.py, and {ctx['n_tests']} automated tests (pytest) cover the package.")

    # 4.2 ------------------------------------------------------------------
    R.h2("4.2 Exploratory Findings")
    R.p(f"{{fig:balance}} shows the class balance: {ctx['churned']:,} customers churned and {ctx['stayed']:,} stayed. "
        f"{{fig:bycat}} shows how the churn rate varies across attributes, with the overall rate "
        f"({pct(ctx['churn_rate'])}) as a reference line. The exploration covers all {ctx['n_attributes']} attributes, "
        "including the three that the model does not use.")
    R.figure(figs / "eda_class_balance.png", "balance", f"Class balance of the target (all {ctx['rows']:,} customers).", 12)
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
        f"**Add-on services.** Customers without Tech Support churn at {pct(rate(ctx, 'Tech Support', 'No'), 0)}, "
        f"against {pct(rate(ctx, 'Tech Support', 'Yes'), 0)} with Tech Support; Online Security shows the same pattern "
        f"({pct(rate(ctx, 'Online Security', 'No'), 0)} against {pct(rate(ctx, 'Online Security', 'Yes'), 0)}).",
        f"**Household and demographics.** Customers with dependents rarely churn "
        f"({pct(rate(ctx, 'Dependents', 'Yes'), 0)}). Senior citizens churn at "
        f"{pct(rate(ctx, 'Senior Citizen', 'Yes'), 0)} against {pct(rate(ctx, 'Senior Citizen', 'No'), 0)}, while "
        f"gender makes almost no difference ({pct(rate(ctx, 'Gender', 'Female'), 1)} for women, "
        f"{pct(rate(ctx, 'Gender', 'Male'), 1)} for men).",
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
    R.table("baselines", "Baseline results on the training set (5-fold CV, mean ± SD). Precision, recall and F1 are "
                         "at the default threshold.",
            ["Model", "Recall at floor", "PR-AUC", "ROC-AUC", "Precision", "Recall", "F1"], rows,
            widths_cm=[3.6, 2.1, 2.1, 2.1, 2.0, 2.0, 2.1], font_size=8)
    fc = ctx["floor_check"]
    flagged = fc[fc.precision_floor.round(2) == round(floor, 2)].customers_flagged_per_100.iloc[0]
    R.p(f"The dummy model never reaches {floor:.0%} precision, so its recall at the floor is zero and its ROC-AUC is "
        "about 0.5. Plain Logistic Regression already ranks customers well (ROC-AUC "
        f"{b.loc['Logistic Regression benchmark', 'roc_auc_mean']:.3f}). {{tab:floorcheck}} and {{fig:basepr}} show "
        f"how its out-of-fold recall changes with the precision floor. At {floor:.0%} it catches "
        f"{pct(ctx['lr_oof'])} of churners while flagging about {flagged:.0f} of every 100 customers, a realistic "
        "call-list size, so the floor was kept.")
    R.table("floorcheck", "Out-of-fold recall of the LR benchmark at different precision floors (training set).",
            ["Precision floor", "Recall at floor", "Customers flagged per 100"],
            [[pct(r.precision_floor, 0), pct(r.recall_at_floor), f"{r.customers_flagged_per_100:.1f}"]
             for r in fc.itertuples()], widths_cm=[4, 4, 5], font_size=9, align="ccc")
    R.figure(figs / "baseline_pr_curve.png", "basepr",
             f"Out-of-fold precision–recall curve of the LR benchmark with the {floor:.0%} precision floor.", 11.5)
    bf = ctx["baseline_folds"]
    lr_folds = bf[bf.model == "Logistic Regression benchmark"].recall_at_floor
    R.p(f"The benchmark's main metric varies considerably between folds (from {lr_folds.min():.3f} to "
        f"{lr_folds.max():.3f}, SD {ctx['lr_cv_std']:.3f}). Recall at a fixed precision is a single point on the PR "
        "curve, and with about 300 churners per validation fold a handful of customers can move it by several points. "
        f"Version 2 therefore fixes the improvement margin at {ctx['margin']:.2f} rather than tying it to this SD "
        f"(Section 3.13): a model must beat the benchmark's {ctx['lr_cv']:.3f} by more than "
        f"{ctx['margin'] * 100:.0f} recall points (reaching {ctx['success_threshold']:.3f}) to count as better, and "
        "the paired fold comparison and nested cross-validation show whether such a gain is reliable. These values "
        "were frozen before any other model was trained ({tab:frozen}).")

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
            ["Variant", "Recall at floor (mean ± SD)", "PR-AUC", "ROC-AUC", "Prec.", "Recall", "F1"], rows,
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
        f"The five best variants lie within {spread * 100:.1f} points of each other, "
        + (f"less than the typical fold-to-fold SD of {typical_sd * 100:.1f} points, so their order is not reliable. "
           if spread < typical_sd else f"with a typical fold-to-fold SD of {typical_sd * 100:.1f} points. ") +
        (f"{weakest} is clearly the weakest model, {weak_gap * 100:.0f} points behind {second_weakest}."
         if weak_gap > 0.05 else f"{weakest} ranks last."))

    piv = tv.pivot(index="model", columns="strategy_key", values="recall_at_floor_mean")
    smote_lower = int((piv["smote"] < piv["none"]).sum())
    cw = piv["class_weight"].dropna()
    cw_lower = int((cw < piv.loc[cw.index, "none"]).sum())
    dflt = tv.groupby("strategy_key")[["precision_mean", "recall_mean"]].mean()
    helped = 6 - smote_lower
    R.p(f"**Effect of the imbalance strategies.** SMOTE-NC lowered the main metric for {smote_lower} of the 6 models "
        f"(and raised it for {helped}), and class weights lowered it for {cw_lower} of the {len(cw)} models that "
        "support them (KNN has no class-weight option). "
        + ("Resampling and reweighting therefore did not consistently help the models rank customers. "
           if smote_lower >= 3 or cw_lower >= 3 else
           "Resampling helped some models, mainly those that struggle with the minority class. ") +
        "What they clearly do is shift the scores upwards: at the default threshold, average recall rises from "
        f"{pct(dflt.loc['none', 'recall_mean'], 0)} (original data) to {pct(dflt.loc['class_weight', 'recall_mean'], 0)} "
        f"(class weights) and {pct(dflt.loc['smote', 'recall_mean'], 0)} (SMOTE-NC), while average precision falls from "
        f"{pct(dflt.loc['none', 'precision_mean'], 0)} to {pct(dflt.loc['class_weight', 'precision_mean'], 0)} and "
        f"{pct(dflt.loc['smote', 'precision_mean'], 0)} (last three columns of {{tab:cvall}}). The same effect can be "
        "obtained by simply lowering the threshold. Comparing models by F1 at the default threshold would therefore "
        "mostly reward the imbalance strategy rather than the quality of the ranking, which is why the main metric "
        "fixes the operating point by a business rule instead.")
    pr_top = tv.loc[tv.pr_auc_mean.idxmax(), "variant"]
    R.p(f"**Threshold-free metrics.** Across the 17 variants, ROC-AUC ranges from {tv.roc_auc_mean.min():.3f} to "
        f"{tv.roc_auc_mean.max():.3f} and PR-AUC from {tv.pr_auc_mean.min():.3f} to {tv.pr_auc_mean.max():.3f}. "
        "The out-of-fold curves of the best variant of each model ({fig:cvpr} and {fig:cvroc}) lie close together; "
        "the weaker models sit visibly lower around the precision floor. The models therefore extract largely the "
        f"same signal from these {ctx['n_features']} attributes." +
        (f" Notably, {short(pr_top)} has the highest PR-AUC ({tv.pr_auc_mean.max():.3f}) yet not the highest recall "
         "at the floor: a better curve overall does not guarantee a better result at the one operating point the "
         "retention team cares about." if pr_top != tv.variant.iloc[0] else ""))
    R.figure(figs / "cv_pr_curves.png", "cvpr", "Out-of-fold precision–recall curves of the best variant per model.", 12.5)
    R.figure(figs / "cv_roc_curves.png", "cvroc", "Out-of-fold ROC curves of the best variant per model.", 12.5)

    # 4.5 ------------------------------------------------------------------
    R.h2("4.5 Model Selection")
    selt = ctx["selection"]
    n_ok = int(selt.meets_auc_targets.sum())
    n_within = int((selt.within_margin_of_top & selt.meets_auc_targets).sum()) if tr["auc_targets_met"] else \
        int(selt.within_margin_of_top.sum())
    best_any = tr["best_cv_variant_any"]
    R.p(f"Applying the frozen rule ({{tab:selection}}): {n_ok} of the 17 variants reach both AUC targets (ROC-AUC ≥ "
        f"{tr['roc_auc_target']:.3f} and PR-AUC ≥ {tr['pr_auc_target']:.3f}). "
        + (f"The variant with the highest recall at the floor overall, {short(best_any)}, misses a target and is "
           "therefore not eligible. " if best_any != tr["top_cv_variant"] else "") +
        f"Among the eligible variants the top one is **{short(tr['top_cv_variant'])}** with a mean recall at the floor "
        f"of {tr['cv_recall_at_floor_top']:.3f}. With the margin of {tr['margin']:.2f}, every eligible variant scoring "
        f"at least {tr['cv_recall_at_floor_top'] - tr['margin']:.3f} counts as tied with it; {n_within} qualify. Among "
        f"them the rule prefers the most interpretable model family, which gives **{short(sel_name)}** (CV recall at "
        f"the floor {tr['cv_recall_at_floor_selected']:.3f} ± {tr['cv_recall_at_floor_selected_std']:.3f}, ROC-AUC "
        f"{sel.roc_auc_mean:.3f}, PR-AUC {sel.pr_auc_mean:.3f}).")
    shown = selt[selt.meets_auc_targets | selt.is_top | selt.selected].head(8) if n_ok else selt.head(8)
    R.table("selection", "The frozen selection rule applied to the cross-validation results (eligible variants, "
                         "highest recall at the floor first).",
            ["Variant", "Recall at floor", "ROC-AUC", "PR-AUC", "Meets AUC targets", "Within margin", "Selected"],
            [[short(r.variant), f"{r.recall_at_floor_mean:.3f}", f"{r.roc_auc_mean:.3f}", f"{r.pr_auc_mean:.3f}",
              "Yes" if r.meets_auc_targets else "No", "Yes" if r.within_margin_of_top else "No",
              "Yes" if r.selected else ""] for r in shown.itertuples()],
            widths_cm=[4.8, 2.0, 1.7, 1.7, 2.0, 1.9, 1.9], font_size=8, align="lcccccc",
            bold_rows=[i for i, r in enumerate(shown.itertuples()) if r.selected])
    pf = ctx["paired"]
    consistent = tr["paired_top_wins_folds"] >= 4 and tr["paired_top_minus_lr_mean"] > 0
    R.p(f"**Did any model beat the benchmark?** The top eligible variant's mean gain over the plain LR benchmark was "
        f"{tr['gain_top_vs_lr'] * 100:+.1f} recall points, " +
        ("more than" if tr["top_beats_lr_by_margin"] else "below") +
        f" the frozen margin ({tr['margin'] * 100:.0f} points). A paired, fold-by-fold comparison ({{tab:paired}}) is "
        "more sensitive because both models are scored on the same customers in each fold: the top variant was ahead "
        f"in {tr['paired_top_wins_folds']} of 5 folds, with a mean paired difference of "
        f"{tr['paired_top_minus_lr_mean'] * 100:+.1f} points (SD {tr['paired_top_minus_lr_std'] * 100:.1f}). " +
        ("The advantage is consistent across folds. " if consistent else
         "The advantage is small and not consistent across folds. ") +
        ("We therefore conclude that, on this dataset, more complex models do not clearly outperform a "
         "well-specified Logistic Regression." if not tr["top_beats_lr_by_margin"] else
         "The top variant therefore beats the benchmark by more than the frozen margin" +
         ("." if consistent else ", but the fold-to-fold evidence is weak, so the gain should be read with care.")))
    if tr["top_cv_variant"] == sel_name:  # one column when the top variant is also the selected one
        R.table("paired", "Fold-by-fold recall at the precision floor (training folds).",
                ["Fold", "LR benchmark (untuned)", f"{short(sel_name)} (top and selected)", "Difference"],
                [[int(r.fold), f"{r.lr_benchmark:.3f}", f"{r.top_variant:.3f}", sgn(r.top_minus_lr, 3)]
                 for r in pf.itertuples()],
                widths_cm=[1.5, 4.0, 6.5, 2.5], font_size=9, align="cccc")
    else:
        R.table("paired", "Fold-by-fold recall at the precision floor (training folds).",
                ["Fold", "LR benchmark", short(tr["top_cv_variant"]), short(sel_name), "Top − LR"],
                [[int(r.fold), f"{r.lr_benchmark:.3f}", f"{r.top_variant:.3f}", f"{r.selected:.3f}",
                  sgn(r.top_minus_lr, 3)] for r in pf.itertuples()],
                widths_cm=[1.5, 3.0, 4.3, 4.3, 2.5], font_size=9, align="ccccc")

    # 4.6 ------------------------------------------------------------------
    R.h2("4.6 Final Model and Test-Set Evaluation")
    params = ", ".join(f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}" for k, v in tr["params"].items())
    calp = tr["calibrator"]
    R.p(f"The selected variant ({params}) was refitted on all {ctx['train_n']:,} training customers. Platt scaling "
        f"({{eq:platt}}) was fitted on its out-of-fold scores (a = {calp['slope']:.3f}, b = {calp['intercept']:.3f}), "
        f"and the high-risk threshold was frozen at a calibrated probability of {tr['threshold_high']:.3f}, the point "
        f"where out-of-fold precision reaches {floor:.0%}. Out of fold, this threshold flags "
        f"{pct(tr['oof_flag_rate'])} of customers. The medium-risk threshold is the average churn rate "
        f"({tr['threshold_medium']:.3f}). The test set was then scored ({{tab:test}}).")
    hm = tr["test_roc_auc_vs_target"]
    rows = [
        [f"Recall at {floor:.0%} precision (best point on the test curve)", f"{t['recall_at_floor']:.3f}",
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
                    f"95% bootstrap confidence intervals ({ctx['n_boot']:,} resamples).",
            ["Metric", "Test value", "95% CI"], rows, widths_cm=[6.8, 4.0, 4.4], font_size=9, align="lcc")
    cm = tr["confusion_matrix"]
    cv_mean, cv_sd = tr["cv_recall_at_floor_selected"], tr["cv_recall_at_floor_selected_std"]
    close = abs(t["recall_at_floor"] - cv_mean) <= cv_sd
    R.p(f"At the frozen threshold the model flags {t['flagged']} customers ({pct(t['flagged'] / t['customers'])} of the "
        f"test set, see {{fig:cm}}). {cm['tp']} of them really churned and {cm['fp']} would have stayed, so precision is "
        f"{pct(t['precision_at_threshold'])}, {precision_phrase(ctx)}. These {cm['tp']} customers are "
        f"{pct(t['recall_at_threshold'])} of all test churners; the other {cm['fn']} churners were not flagged. "
        f"Two recall figures are reported because they answer different questions: recall at the frozen threshold "
        f"({pct(t['recall_at_threshold'])}) is what the team gets with the threshold fixed on training data, while "
        f"recall at the floor ({pct(t['recall_at_floor'])}) is the best any threshold could have done on these test "
        f"customers ({{fig:testpr}}). "
        f"The test scores are {'lower than' if t['recall_at_floor'] < cv_mean - 0.005 else 'close to'} the "
        f"cross-validation estimates (recall at the floor {t['recall_at_floor']:.3f} against {cv_mean:.3f} ± {cv_sd:.3f}; "
        f"PR-AUC {t['pr_auc']:.3f} against {sel.pr_auc_mean:.3f}; ROC-AUC {t['roc_auc']:.3f} against "
        f"{sel.roc_auc_mean:.3f}). " +
        ("The recall difference is within one fold-to-fold SD, so it is consistent with ordinary sampling variation. "
         if close else
         "The difference is larger than one fold-to-fold SD and should be kept in mind when using the model. ") +
        f"The confidence intervals are wide (for example {ci_text(*ci['recall_at_threshold'])} for recall at the "
        f"threshold) because the test set contains only {t['churners']} churners. A one-sided Hanley–McNeil test "
        f"({{eq:hanley}}) of the test ROC-AUC against the frozen target of {tr['roc_auc_target']:.3f} gives z = "
        f"{hm['z']:.2f} and {p_eq(hm['p_value'])}: " +
        ("the test ROC-AUC is significantly above the target." if hm["p_value"] < 0.05 else
         ("the test ROC-AUC is below the target, but the shortfall is not statistically significant (it is smaller "
          "than the test set's sampling error, and the target is the benchmark's own cross-validation score)."
          if hm["z"] < 0 else
          "the test ROC-AUC is not significantly different from the target, which is expected because the target is "
          "the benchmark's own score.")))
    R.figure(figs / "test_confusion_matrix.png", "cm", "Confusion matrix on the test set at the frozen high-risk threshold.", 9.5)
    R.figure(figs / "test_pr_curve.png", "testpr", "Test-set precision–recall curve with the frozen operating point.", 11.5)
    R.p(f"**Comparison with version 1.** The version 1 model ({short(V1['variant'])}, {V1['n_features']} attributes) "
        f"reached a test recall at the floor of {V1['test_recall']:.3f} and a ROC-AUC of {V1['test_roc']:.3f} on the "
        f"same test customers; version 2 reaches {t['recall_at_floor']:.3f} and {t['roc_auc']:.3f}. "
        + ("The difference is well inside the confidence intervals above. "
           if ci["recall_at_floor"][0] <= V1["test_recall"] <= ci["recall_at_floor"][1] else
           "The version 1 value lies outside the version 2 confidence interval. ") +
        "Because version 2 was designed after the version 1 test result was known, this comparison is descriptive "
        "only (Section 3.13); the changes were driven by training-set evidence and bug fixes.")

    oc, tc = tr["oof_calibration"], tr["test_calibration"]
    gap = tr["test_mean_predicted_risk"] - tr["test_observed_churn_rate"]
    R.p(f"**Calibration.** {{fig:calib}} compares predicted probabilities with observed churn rates in ten equal-size "
        f"groups of test customers, and {{tab:calib}} gives the metrics of {{eq:calib}}. The mean predicted risk "
        f"({pct(tr['test_mean_predicted_risk'])}) " + ("matches" if abs(gap) < 0.02 else "is close to") +
        f" the observed churn rate ({pct(tr['test_observed_churn_rate'])}), the expected calibration error is "
        f"{pct(tc['ece'])}, and the calibration slope is {tc['slope']:.2f} " +
        ("(close to the ideal 1)" if abs(tc["slope"] - 1) <= 0.15 else
         ("(below 1: the predictions are slightly too extreme)" if tc["slope"] < 1 else
          "(above 1: the predictions are slightly too cautious)")) +
        ". A predicted 40% therefore means roughly 40%, which makes the probabilities in the demo and its value "
        "estimate meaningful.")
    R.table("calib", "Calibration of the final model: out-of-fold training scores and test set.",
            ["Data", "Brier score", "Log loss", "ECE (10 bins)", "Calibration slope", "Calibration intercept"],
            [["Training (out-of-fold)", f"{oc['brier']:.3f}", f"{oc['log_loss']:.3f}", f"{oc['ece']:.3f}",
              f"{oc['slope']:.2f}", f"{oc['intercept']:.2f}"],
             ["Test", f"{tc['brier']:.3f}", f"{tc['log_loss']:.3f}", f"{tc['ece']:.3f}", f"{tc['slope']:.2f}",
              f"{tc['intercept']:.2f}"]],
            widths_cm=[3.6, 2.2, 2.0, 2.4, 2.8, 3.0], font_size=9, align="lccccc")
    R.figure(figs / "test_calibration.png", "calib", "Calibration of the final model on the test set (ten equal-size groups).", 9.5)

    tiers = ctx["tiers"].set_index("tier")
    R.p(f"**Risk tiers.** {{tab:tiers}} shows the three tiers the demo uses. The High tier holds "
        f"{pct(tiers.loc['High', 'share_of_customers'], 0)} of test customers but "
        f"{pct(tiers.loc['High', 'share_of_churners'], 0)} of the churners; together with the Medium tier it covers "
        f"{pct(tiers.loc['High', 'share_of_churners'] + tiers.loc['Medium', 'share_of_churners'], 0)} of churners. "
        f"Only {pct(tiers.loc['Low', 'churn_rate'], 0)} of Low-risk customers churned.")
    R.table("tiers", "Test customers and churners per risk tier.",
            ["Tier", "Customers", "Share of customers", "Churners", "Churn rate", "Share of churners"],
            [[name, int(r.customers), pct(r.share_of_customers, 0), int(r.churners), pct(r.churn_rate, 0),
              pct(r.share_of_churners, 0)] for name, r in tiers.iterrows()],
            widths_cm=[2.0, 2.2, 3.0, 2.2, 2.4, 3.0], font_size=9, align="lccccc")

    err = ctx["errors"].set_index("cell")
    fn, fp, tp = err.loc["Missed churner (FN)"], err.loc["Wasted offer (FP)"], err.loc["Caught churner (TP)"]
    R.p(f"**Error analysis.** {{tab:errors}} profiles the customers in each cell of the confusion matrix. The missed "
        f"churners look quite different from the caught ones: their median tenure is {fn.median_tenure_months:.0f} "
        f"months (caught churners: {tp.median_tenure_months:.0f}), only {pct(fn.share_month_to_month, 0)} are on "
        f"month-to-month contracts (caught: {pct(tp.share_month_to_month, 0)}) and their mean predicted risk is "
        f"{pct(fn.mean_predicted_risk, 0)}. They leave without showing the patterns the model has learned, which "
        "suggests that the missing information (usage, complaints, competitor offers) is not in the data. The wasted "
        f"offers go to customers who look like churners ({pct(fp.share_month_to_month, 0)} month-to-month, "
        f"{pct(fp.share_fiber, 0)} fibre optic), so they are a natural cost of a risk-based list rather than a fault "
        "of the model.")
    R.table("errors", "Profile of test customers in each cell of the confusion matrix.",
            ["Cell", "Customers", "Mean risk", "Median tenure", "Mean monthly bill", "Month-to-month", "Fibre",
             "Electronic check"],
            [[name, int(r.customers), pct(r.mean_predicted_risk, 0), f"{r.median_tenure_months:.0f} mo",
              f"${r.mean_monthly_charges:.0f}", pct(r.share_month_to_month, 0), pct(r.share_fiber, 0),
              pct(r.share_electronic_check, 0)] for name, r in err.iterrows()],
            widths_cm=[3.4, 1.7, 1.6, 1.8, 2.0, 2.0, 1.5, 2.0], font_size=8, align="lccccccc")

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

    coefs = ctx["coefs"]
    if "coefficient" in coefs.columns:
        top = coefs.head(10)
        R.p("**Model coefficients.** Because the final model is a Logistic Regression, its coefficients can be read "
            "directly ({tab:coefs}). Each coefficient is the change in the log-odds of churn when the customer has "
            "that value instead of the reference value (for the numeric attributes: per standard deviation); the odds "
            "ratio exp(β) is the factor by which the odds change. "
            + ("Coefficients set to zero by the L1 penalty are omitted. " if (coefs.coefficient == 0).any() else "")
            + "SHAP values (Section 4.7) convert these coefficients into contributions for each customer.")
        R.table("coefs", "The ten largest coefficients of the final Logistic Regression (log-odds).",
                ["Encoded attribute", "Coefficient", "Odds ratio"],
                [[coef_label(r), sgn(r.coefficient, 3), f"{r.odds_ratio:.2f}"] for r in top.itertuples()
                 if r.coefficient != 0],
                widths_cm=[8.0, 3.0, 3.0], font_size=9, align="lcc")
    elif "importance" in coefs.columns:
        top = coefs.head(10)
        R.p("**Model importances.** {tab:coefs} lists the encoded attributes with the largest impurity importance in "
            "the final model; Section 4.7 explains the model with SHAP, which also shows the direction of each effect.")
        R.table("coefs", "The ten encoded attributes with the largest impurity importance in the final model.",
                ["Encoded attribute", "Importance"],
                [[coef_label(r), f"{r.importance:.3f}"] for r in top.itertuples()],
                widths_cm=[9.0, 3.0], font_size=9, align="lc")

    # 4.7 ------------------------------------------------------------------
    R.h2("4.7 Interpretation with SHAP")
    imp, coll, unit = ctx["shap_imp"], ctx["shap_coll"], ctx["shap_unit"]
    R.p("**Grouping related attributes.** Tenure correlates with Total Charges at r = "
        f"{coll['corr_tenure_total_charges']:.2f}, because the total bill grows with every month a customer stays. "
        "When two attributes overlap this much, the model can spread their joint effect between them in many "
        "equivalent ways, so the SHAP value of each one alone is not meaningful. Because SHAP values add up exactly, "
        "the sum over a group of related attributes is a correct attribution for the group. We therefore report "
        f"explanations for {len(imp)} attribute groups ({{tab:shap}}); the per-attribute values are saved with the "
        "other result tables for reference. Monthly Charges, which caused the strongest offsetting effects in version "
        "1, is no longer a model input (Section 3.3).")
    top4 = imp.head(4)
    small = imp[imp.share_of_total < 0.03]
    R.p("{fig:shapbar} and {tab:shap} rank the groups by mean absolute SHAP value on the test set. "
        f"{join(top4.group)} together account for {pct(top4.share_of_total.sum(), 0)} of the total "
        "attribution." +
        (f" {group_words(small.group).capitalize()} contribute{'s' if len(small) == 1 else ''} less than 3%."
         if len(small) else ""))
    R.table("shap", "Global SHAP importance per attribute group (test set).",
            ["Rank", "Attribute group", "Attributes in the group", "Mean |SHAP|", "Share"],
            [[i + 1, r.group, members_text(r.members), f"{r.mean_abs_shap:.3f}", pct(r.share_of_total)]
             for i, r in enumerate(imp.itertuples())],
            widths_cm=[1.2, 4.0, 6.6, 2.2, 1.8], font_size=8.5, align="cllcc")
    R.figure(figs / "shap_importance.png", "shapbar", "Mean absolute SHAP value per attribute group (test set).", 12.5)

    sv = lambda grp, s: seg_value(ctx, grp, s)  # noqa: E731
    R.p("**Direction of the effects.** Mean |SHAP| shows how much the model relies on a group, not in which "
        "direction. {fig:segments} and {tab:shapdir} therefore show the average SHAP value of each group for the test "
        f"customers in each segment ({unit}); positive values push the predicted risk up and negative values pull it "
        f"down. The newest customers (0–6 months) receive the largest push towards churn "
        f"({sgn(sv('Tenure & total charges', '0-6 months'))}) and customers with 49–72 months the largest push away "
        f"({sgn(sv('Tenure & total charges', '49-72 months'))}). Month-to-month contracts raise the risk "
        f"({sgn(sv('Contract', 'Month-to-month'))}) and two-year contracts lower it strongly "
        f"({sgn(sv('Contract', 'Two year'))}). Through the services group, fibre-optic customers are pushed up "
        f"({sgn(sv('Services', 'Fiber optic'))}), while DSL customers ({sgn(sv('Services', 'DSL'))}) and customers "
        f"without internet ({sgn(sv('Services', 'No'))}) are pushed down. Having dependents lowers the risk "
        f"({sgn(sv('Partner & dependents', 'Yes'))}), and payment by electronic check "
        f"({sgn(sv('Payment method', 'Electronic check'))}) and paperless billing "
        f"({sgn(sv('Paperless billing', 'Yes'))}) raise it.")
    R.figure(figs / "shap_by_segment.png", "segments",
             "Average SHAP value of each attribute group by customer segment (test set).", 12.5)
    seg = ctx["shap_seg"]
    dir_rows = []
    for grp in imp.group:
        blk = seg[seg.group == grp]
        up_s = blk[blk.mean_shap > 0].sort_values("mean_shap", ascending=False)
        dn_s = blk[blk.mean_shap < 0].sort_values("mean_shap")
        fmt = lambda d: "; ".join(f"{dash(r.label)} ({sgn(r.mean_shap)})" for r in d.itertuples()) or "–"  # noqa: E731
        dir_rows.append([grp, fmt(up_s), fmt(dn_s)])
    R.table("shapdir", f"Average SHAP value of each attribute group by customer segment (test set, {unit}).",
            ["Attribute group", "Segments pushed towards churn", "Segments pushed away from churn"], dir_rows,
            widths_cm=[3.6, 6.0, 6.2], font_size=8.5, align="lll")
    R.p("{fig:dep} plots the contribution of tenure and total charges against tenure. It is largest for brand-new "
        "customers and falls as tenure grows, turning negative for long-standing customers; for the same tenure the "
        "points spread out because Total Charges also depends on the size of the monthly bill. These findings agree "
        "with the exploratory analysis in Section 4.2, which gives confidence that the model relies on sensible "
        "patterns rather than artefacts of the data.")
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
    R.h2("4.8 Fairness Check: Gender and Senior Citizen")
    sg, st, ab = ctx["subgroups"], ctx["subgroup_tests"], ctx["ablation"]
    R.p("The model does not use Gender or Senior Citizen, but it could still treat these groups differently through "
        "related attributes (Section 3.10). {tab:subgroups} breaks the test results down by group at the frozen "
        "threshold, with bootstrap confidence intervals; {tab:ztests} tests each difference with a two-proportion "
        "z-test ({eq:ztest}); and {tab:ablation} shows what happens in cross-validation when the attributes are added "
        "back.")
    R.table("subgroups", "Test-set results by demographic group at the frozen threshold (95% bootstrap CIs).",
            ["Group", "Customers", "Churn rate", "Flag rate", "Precision (CI)", "Recall (CI)", "ROC-AUC (CI)"],
            [[f"{r.attribute}: {r.group}", int(r.customers), pct(r.churn_rate, 0), pct(r.flag_rate, 0),
              f"{pct(r.precision_at_threshold, 0)} ({ci_text(r.precision_ci_low, r.precision_ci_high)})",
              f"{pct(r.recall_at_threshold, 0)} ({ci_text(r.recall_ci_low, r.recall_ci_high)})",
              f"{r.roc_auc:.3f} ({r.roc_auc_ci_low:.3f}–{r.roc_auc_ci_high:.3f})"] for r in sg.itertuples()],
            widths_cm=[3.0, 1.6, 1.5, 1.5, 2.8, 2.8, 2.8], font_size=7.5, align="lcccccc")
    R.table("ztests", "Two-proportion z-tests of the subgroup differences on the test set.",
            ["Attribute", "Comparison", "Metric", "Rate A", "Rate B", "z", "p-value"],
            [[r.attribute, r.comparison, r.metric, pct(r.rate_a, 1), pct(r.rate_b, 1),
              "n/a" if r.z != r.z else f"{r.z:.2f}", pval(r.p_value)] for r in st.itertuples()],
            widths_cm=[2.8, 3.2, 2.0, 1.8, 1.8, 1.6, 1.8], font_size=8.5, align="lllcccc")
    findings = subgroup_findings(ctx)
    srow = sg[sg.attribute == "Senior Citizen"].set_index("group")
    flag_test = st[(st.attribute == "Senior Citizen") & (st.metric == "flag rate")]
    prec_rec = st[st.metric.isin(["precision", "recall"])]
    R.p(f"Seniors churn much more often than other customers in the test set ({pct(srow.loc['Yes', 'churn_rate'], 0)} "
        f"against {pct(srow.loc['No', 'churn_rate'], 0)}), so the model flags a larger share of them "
        f"({pct(srow.loc['Yes', 'flag_rate'], 0)} against {pct(srow.loc['No', 'flag_rate'], 0)}"
        + (f", {p_eq(flag_test.p_value.iloc[0])}" if len(flag_test) else "") + "). "
        "A different flag rate is expected when churn rates differ; what matters for fairness is whether the flags "
        "are equally accurate. "
        + ("Precision and recall do not differ significantly between the groups for either attribute (all p ≥ "
           f"{prec_rec.p_value.min():.2f}). " if (prec_rec.p_value >= 0.05).all() else
           "At the 5% level the tests find differences in " + join(subgroup_findings(ctx)) + ". ")
        + f"The groups are small (for example {int(srow.loc['Yes', 'customers'])} seniors), so the confidence "
        "intervals are wide and only large gaps could be detected."
        + (f" Ranking quality is a different matter: within the senior group the ROC-AUC is "
           f"{srow.loc['Yes', 'roc_auc']:.3f} ({srow.loc['Yes', 'roc_auc_ci_low']:.3f}–"
           f"{srow.loc['Yes', 'roc_auc_ci_high']:.3f}) against {srow.loc['No', 'roc_auc']:.3f} for other customers, "
           "so the model separates senior churners from senior stayers less well. At the chosen threshold this does "
           "not show up as lower precision or recall, but it is a reason to keep monitoring this group."
           if srow.loc['Yes', 'roc_auc_ci_high'] < srow.loc['No', 'roc_auc'] else ""))
    base = ab.iloc[0]
    deltas = ab.iloc[1:]
    R.table("ablation", "Reverse ablation: the selected variant with the demographic attributes added back "
                        "(5-fold CV on the training set; difference paired by fold).",
            ["Setting", "Attributes", "Recall at floor", "PR-AUC", "ROC-AUC", "Diff. vs final"],
            [[r.setting, int(r.attributes), f"{r.recall_at_floor_mean:.3f} ± {r.recall_at_floor_std:.3f}",
              f"{r.pr_auc_mean:.3f}", f"{r.roc_auc_mean:.3f}",
              "—" if i == 0 else f"{r.paired_diff_vs_final_mean * 100:+.1f} ± {r.paired_diff_vs_final_std * 100:.1f} pts"]
             for i, r in enumerate(ab.itertuples())],
            widths_cm=[4.8, 1.8, 2.8, 1.7, 1.7, 3.0], font_size=8.5, align="lccccc")
    mx = deltas.paired_diff_vs_final_mean.abs().max()
    R.p(f"Adding Gender, Senior Citizen or both back to the selected variant changes cross-validated recall at the "
        f"floor by at most {mx * 100:.1f} points (paired by fold), against a fold-to-fold SD of "
        f"{base.recall_at_floor_std * 100:.1f} points. "
        + ("Leaving them out therefore costs nothing measurable, which confirms the decision of Section 3.3. "
           if mx <= ctx["margin"] else
           "At least one of them would add more than the frozen margin; the decision to leave them out trades this "
           "for lower fairness risk. ")
        + ("We found no sign that the model works worse for any of these groups. " if not findings else "")
        + "The team should keep monitoring precision and recall per group, because the groups are small and the "
          "situation can change with new data.")

    robustness_section(R, ctx)

    # 4.10 -----------------------------------------------------------------
    R.h2("4.10 Demo Application")
    R.p("The Streamlit application (app/streamlit_app.py) puts the model in the hands of the retention team. It has "
        "three tabs:")
    R.bullets([
        "**Score one customer.** The user starts from an example profile or enters contract, tenure, services, billing "
        "and household details; gender and age group are not asked for because the model does not use them. "
        "Dependent fields stay consistent (for example, add-on services become 'No internet service' when there is "
        "no internet). The app shows the calibrated churn probability, the High / Medium / Low label, a chart of the "
        "attribute groups that raise or lower this customer's risk, and suggestions linked to the groups that raise "
        "it most. Low-risk customers get no call suggestion.",
        "**Score a customer list.** The user uploads a CSV or Excel file; the app returns every customer's probability "
        "and label, sorted by risk, with counts per risk level and a download button for the call list. Below the "
        "list, a retention value estimate applies {eq:ev} to compare four plans (call the High-risk customers, High "
        "and Medium, everyone, or only customers with a positive expected value). The six assumptions (call cost, "
        "offer cost, profit margin, share of churners saved, extra months kept and share of loyal customers who take "
        "the offer anyway) are set by the user and are not results of this project.",
        "**About the model.** The selected model, its test metrics with confidence intervals, the cross-validation "
        "table and the global SHAP chart.",
    ])
    shots = [("app1", "app_profile_a.png", "Demo: result for hypothetical Profile A (score, risk label, suggested "
                                           "actions and grouped SHAP factors).", 15.5)]
    wi = ctx.get("whatif")
    have_whatif = wi and (ctx["assets"] / "app_whatif.png").exists()
    R.p("{fig:app1} shows the result for Profile A."
        + (" Because every input can be changed, the team can ask what-if questions. Moving Profile A to a two-year "
           f"contract with automatic card payment lowers its churn probability from {pct(wi['before'], 0)} "
           f"({wi['before_label']}) to {pct(wi['after'], 0)} ({wi['after_label']}) ({{fig:app3}}); the short tenure "
           "still raises the risk." if have_whatif else ""))
    if have_whatif:
        shots.append(("app3", "app_whatif.png", "Demo: the same customer on a two-year contract with automatic card "
                                                "payment.", 15.5))
    shots.append(("app2", "app_batch.png", "Demo: scoring a list of hypothetical customers, sorted by risk.", 15.5))
    shots.append(("app4", "app_value.png", "Demo: retention value estimate for the same list with the default "
                                           "assumptions.", 15.5))
    for key, fname, cap, w in shots:
        path = ctx["assets"] / fname
        if path.exists():
            R.figure(path, key, cap, w)
    if (ctx["assets"] / "app_batch.png").exists():
        R.p("{fig:app2} shows a scored customer list"
            + (" and {fig:app4} the value estimate for it." if (ctx["assets"] / "app_value.png").exists() else "."))
    if wi and wi.get("value_plans"):
        a = wi["value_assumptions"]
        plans = wi["value_plans"]
        best = max(plans, key=lambda v: v["net_value_per_1000"])
        vp = {v["plan"]: v for v in plans}
        hi, hm, ev = (vp["High risk only (call list)"], vp["High and Medium risk"],
                      vp["Only where the expected value is positive"])
        R.p(f"To show what the estimate does, {{tab:value}} applies it to the {t['customers']:,} test customers with "
            f"the demo's default assumptions: a call costs ${a['call_cost']:.0f}, an accepted offer ${a['offer_cost']:.0f}, "
            f"the profit margin is {a['gross_margin']:.0%} of the monthly bill, the offer keeps {a['save_rate']:.0%} of "
            f"real churners for {a['months_kept']:.0f} extra months, and {a['non_churn_accept_rate']:.0%} of customers "
            "who would have stayed take the offer anyway. These are round illustrative numbers, not measured costs, so "
            "the table shows how the plans compare under one set of assumptions, not what a campaign would earn.")
        R.table("value", "Illustrative retention value per 1,000 customers (test set, default demo assumptions).",
                ["Plan", "Customers called", "Expected churners reached", "Expected net value"],
                [[v["plan"], f"{v['customers_called_per_1000']:,}", f"{v['expected_churners_reached_per_1000']:.0f}",
                  money(v["net_value_per_1000"])] for v in plans],
                widths_cm=[6.4, 3.0, 3.4, 3.2], font_size=9, align="lccc")
        R.p(f"Under these assumptions calling everyone loses money, because most offers go to customers who would have "
            f"stayed. The High-risk list earns {money(hi['net_value_per_1000'])} per 1,000 customers; "
            + (f"adding the Medium tier raises this to {money(hm['net_value_per_1000'])}, because a Medium customer "
               f"still churns often enough to cover the call and the wasted offers. "
               if hm["net_value_per_1000"] > hi["net_value_per_1000"] else
               f"adding the Medium tier lowers it to {money(hm['net_value_per_1000'])}. ")
            + f"Calling only customers with a positive expected value earns the most ({money(ev['net_value_per_1000'])}), "
            f"with {ev['customers_called_per_1000']} calls per 1,000 customers. The cut-off that maximises value "
            "depends entirely on the costs and the save rate, which is why the team should replace the defaults with "
            "measured values before choosing a plan.")
    R.p("The app loads the saved model once and scores a customer in well under a second. An uploaded file must "
        f"contain the {ctx['n_features']} model attribute columns; Monthly Charges is optional (it is estimated from "
        "the fitted price list when missing) and app/sample_customers.csv is a ready-made example. Column names and "
        "values are matched ignoring upper and lower case; unknown categories, missing numbers, duplicate columns and "
        "unreadable files produce a message that names the rows to fix instead of an error; values outside the "
        "training range and impossible service combinations are scored with a warning. This logic lives in "
        "src/scoring.py and is covered by the automated tests (Section 6.2). A public copy runs on Streamlit "
        f"Community Cloud ({APP_URL}).")

    # 4.11 -----------------------------------------------------------------
    R.h2("4.11 Assessment of the Success Criteria")
    rows = criteria(ctx)
    R.table("criteria", "Success criteria from Section 3.8 and whether they were met.",
            ["Criterion", "Result", "Met?"], rows, widths_cm=[5.6, 8.2, 2.2], font_size=8.5, align="llc")
    R.p("{tab:criteria} checks each criterion. " + criteria_text(ctx, rows))


# ---------------------------------------------------------------------------
# Chapter 5
# ---------------------------------------------------------------------------
def chapter5(R, ctx):
    R.set_chapter(5)
    tr, t, ci = ctx["test"], ctx["test"]["test"], ctx["test"]["test_ci95"]
    imp = ctx["shap_imp"]
    g = ctx["gains"].set_index("top_share_contacted")
    up, down = shap_directions(ctx, n=4)
    tv = tuned(ctx)
    piv = tv.pivot(index="model", columns="strategy_key", values="recall_at_floor_mean")
    orig_ge_smote = int((piv["none"] >= piv["smote"]).sum())
    best_models = tv.groupby("model")["recall_at_floor_mean"].max().sort_values(ascending=False)
    rb = ctx.get("robust")
    lead = robust_lead(ctx)
    findings = subgroup_findings(ctx)
    R.h1("Chapter 5  Conclusion and Suggestions")
    R.h2("5.1 Conclusions")
    R.p("This project applied the full KDD process to the IBM Telco Customer Churn data to support a retention team's "
        "decision about whom to contact. The answers to the research questions are:")
    R.bullets([
        f"**RQ1 – Best model.** Under the business rule of recall at a {ctx['floor']:.0%} precision floor, the best "
        f"cross-validated variant that met the AUC targets was {short(tr['top_cv_variant'])} "
        f"({pct(tr['cv_recall_at_floor_top'])} of churners caught), followed by the best variants of "
        f"{join([m for m in best_models.index if not tr['top_cv_variant'].startswith(m)][:3])}. Training on the "
        f"original class distribution worked as well as or better than SMOTE-NC for {orig_ge_smote} of the 6 models; "
        "resampling and class weights mainly shifted the scores.",
        "**RQ2 – Beating the baselines.** Every tuned model beat the dummy baseline by a wide margin (the dummy never "
        "reaches the precision floor). " +
        (f"No model beat the plain Logistic Regression benchmark by more than the frozen margin of "
         f"{tr['margin'] * 100:.0f} points (best gain {tr['gain_top_vs_lr'] * 100:+.1f} points). "
         if not tr["top_beats_lr_by_margin"] else
         f"The best model beat Logistic Regression by {tr['gain_top_vs_lr'] * 100:+.1f} points, more than the margin"
         + (", although the gain is smaller than the fold-to-fold SD. " if not tr["top_beats_lr_by_fold_std"] else ". ")) +
        f"By the frozen rule we selected {short(tr['selected_variant'])}. On the test set it reached precision "
        f"{pct(t['precision_at_threshold'])} and recall {pct(t['recall_at_threshold'])} at the frozen threshold "
        f"(recall at the floor {pct(t['recall_at_floor'])}), ROC-AUC {t['roc_auc']:.3f} and PR-AUC {t['pr_auc']:.3f}, "
        "with well-calibrated probabilities." +
        ((f" Stage 07 adds a caveat: under nested cross-validation {rb['nested_best_other_model']} scored "
          f"{rb['nested_best_other_minus_lr'] * 100:+.1f} points above Logistic Regression, more than the margin but "
          "well within the fold-to-fold SD, while the full selection procedure reached "
          f"{pct(rb['procedure_mean'])} on held-out folds against {pct(rb['procedure_lr_mean'])} for always using "
          "Logistic Regression. Logistic Regression is a defensible choice, not a clear winner."
          if rb["nested_best_other_minus_lr"] > rb["margin"] else
          f" Nested cross-validation confirms the picture: the selection procedure reached "
          f"{pct(rb['procedure_mean'])} on held-out folds against {pct(rb['procedure_lr_mean'])} for always using "
          "Logistic Regression.") if rb else ""),
        f"**RQ3 – Drivers of risk.** Grouped SHAP values show that {group_words(imp.group.head(4))} drive the "
        f"predictions most ({pct(imp.share_of_total.head(4).sum(), 0)} of the total attribution). The model raises "
        f"the risk for customers with {join(segment_text(r.group, r.label) for r in up.itertuples())}, and lowers it "
        f"for customers with {join(segment_text(r.group, r.label) for r in down.itertuples())}.",
        "**RQ4 – Fairness.** The model does not use gender or age group. It flags seniors more often because they "
        "churn more often, but " +
        ("precision and recall do not differ significantly between men and women or between seniors and other "
         "customers. " if not [f for f in findings if f.startswith(("precision", "recall"))] else
         "some precision or recall differences are significant (Section 4.8) and should be monitored. ") +
        "Adding the two attributes back would not improve the model measurably.",
    ])
    R.p("All five objectives were addressed: a leakage-free, tested pipeline (O1); a fair comparison of 17 variants in "
        "a single results table (O2); an evaluation against the frozen criteria (O3); SHAP explanations served in a "
        "working demo (O4); and robustness and fairness checks (O5). " +
        (("The quantitative part of O3, beating Logistic Regression by the frozen margin, was not met. This is a "
          "finding rather than a failure: it tells the company that a simple, transparent and cheap-to-run model is "
          "sufficient for this data, and that further gains must come from better data rather than more complex "
          "algorithms." if not lead else
          "The quantitative part of O3, beating Logistic Regression by the frozen margin, was not met in the main "
          "comparison. This is a finding rather than a failure: a simple, transparent and cheap-to-run model is close "
          f"to the best this data allows. Stage 07 shows that the gap is small in both directions: with "
          f"{'fresh outer folds' if lead[2] == 'nested' else 'a larger search'}, {lead[0]} scores "
          f"{lead[1] * 100:.1f} points higher (Section 4.9), within the fold-to-fold variation. Larger gains are more "
          "likely to come from better data than from more complex algorithms.")
         if not tr["top_beats_lr_by_margin"] else
         "The best model beat Logistic Regression by the frozen margin, but the size of the gain should be weighed "
         "against the extra complexity and the fold-to-fold variation."))
    R.h2("5.2 Recommendations for the Retention Team")
    R.bullets([
        f"**Start with the High-risk list as the call list.** It covers about {pct(t['flagged'] / t['customers'], 0)} "
        f"of customers, and on the test set {pct(t['precision_at_threshold'], 0)} of them were real churners. If "
        f"capacity is fixed instead, work down the ranked list: the riskiest 20% of customers contain about "
        f"{pct(g.loc[0.2, 'share_of_churners_reached'], 0)} of all churners. "
        + ("Once the real costs and save rate are known, use the value estimate to decide whether to extend the list: "
           "with the illustrative defaults, calling Medium-risk customers as well adds value ({tab:value})."
           if value_extends(ctx) else
           "Once the real costs and save rate are known, use the value estimate to check where to stop the list."),
        "**Target the levers the model shows.** Offer incentives to move new month-to-month customers to one- or "
        "two-year contracts; bundle Tech Support and Online Security for fibre customers; encourage automatic payment "
        "instead of electronic checks.",
        "**Focus on the first year.** More than half of customers in their first six months churned, so an onboarding "
        "programme for new customers is likely to pay off.",
        "**Measure the effect of offers.** Keep a random control group among flagged customers to learn which offers "
        "actually prevent churn, since SHAP shows association rather than cause. Replace the value-estimate "
        "assumptions in the demo with the measured save rate and offer costs.",
        f"**Monitor and retrain.** Track the precision of each call list. If it falls clearly below {ctx['floor']:.0%}, "
        "recalibrate or retrain the model on recent data, and keep checking precision and recall per customer group.",
    ])
    R.h2("5.3 Limitations")
    R.bullets([
        "The data is IBM sample data for a fictional company covering one region and one quarter; results may not "
        "transfer to real customers.",
        "The snapshot has no time dimension and was taken after some customers had left, so the model classifies "
        "customers in this snapshot rather than forecasting the next quarter.",
        "The test set was used twice: once for version 1 and once for version 2. Every version 2 change was justified "
        "on training data or by a bug, but the version 2 test result is no longer a completely untouched estimate "
        "(Section 3.13).",
        f"The test set contains only {t['churners']} churners, so test metrics have wide confidence intervals "
        f"(for example {ci_text(*ci['recall_at_threshold'])} for recall at the threshold), and subgroup comparisons can "
        "only detect large gaps.",
        "Costs enter only through the precision floor; real offer costs and customer value were not available. The "
        "demo's value estimate shows how they would enter, but its money figures rest on the user's assumptions.",
        "Hyperparameters were tuned and the model was selected on the same five folds, so the stage 03 scores of the "
        "top variants are slightly optimistic" +
        (f"; nested cross-validation puts the optimism at about {rb['mean_optimism'] * 100:.1f} points on average "
         "(Section 4.9)" + (f", enough to change the order of Logistic Regression and {rb['nested_best_other_model']}."
                            if rb["nested_best_other_minus_lr"] > 0 else ".") if rb else "."),
        "SMOTE-NC chooses each categorical value of a synthetic customer independently, which can create inconsistent "
        "customers (for example no internet service but online backup).",
    ])
    R.h2("5.4 Suggestions for Future Work")
    R.bullets([
        "Build the mining table from a data warehouse at a fixed cut-off date, with time-stamped usage, complaints, "
        "support tickets and satisfaction, and predict churn in the following period instead of classifying a "
        "snapshot (Section 2.1).",
        "Replace the fixed precision floor with a profit-based threshold (Verbeke et al., 2012) using real offer costs "
        "and customer lifetime value, and model uplift (who can be persuaded by an offer) rather than risk alone, "
        "evaluated with A/B tests.",
        "Try a tabular foundation model such as TabPFN (Hollmann et al., 2025), which targets datasets of this size, "
        "and interpretable hybrids such as the logit leaf model (De Caigny et al., 2018), and compare them with the "
        "same frozen rule and nested cross-validation.",
        "Use a fresh test sample (for example the next quarter's customers) to obtain an untouched estimate of the "
        "version 2 model.",
        "Deploy the demo with authentication and logging, monitor precision per customer group, and schedule regular "
        "recalibration.",
    ])
