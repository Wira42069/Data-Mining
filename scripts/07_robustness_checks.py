"""
Stage 7 - Robustness checks of the model comparison (training data only).

These checks do not change the frozen selection rule, the final model or its test
result; they ask whether the comparison in stage 03 holds up. The test set is not
read here.

1. Nested cross-validation. Stage 03 tunes and scores each variant on the same five
   folds, so its best scores are slightly optimistic (the tuning saw those folds).
   Here every outer fold is held out completely. For each of the 6 models, the inner
   loop (3 folds of the other four outer folds) tunes every imbalance strategy with
   12 random candidates and keeps the strategy + settings with the best inner score;
   that model is then scored on the held-out fold. So the choice of imbalance
   strategy is also part of what is being validated.
   The same loop audits the whole procedure: in each outer fold the frozen selection
   rule (AUC targets, 0.02 margin, interpretability order; src/selection.py) is
   applied to the inner scores, and the chosen model is scored on the outer fold.
2. Search budget. XGBoost and Random Forest have larger search spaces than Logistic
   Regression. Three variants are re-tuned with 60 candidates on the stage 03 folds
   (the first candidates are the same ones stage 03 tried).
3. Attribute checks on the selected variant (same search budget as stage 03):
   with Monthly Charges added back, without Total Charges, and (if Logistic
   Regression was selected) with an L2 penalty only.

Every unit is cached in models/robustness_cache/, so an interrupted run resumes.

Input : models/train_test_split.json, reports/frozen_criteria.json,
        reports/tables/cv_model_comparison.csv, cv_fold_scores.csv, reports/test_results.json
Output: reports/tables/robust_nested_cv.csv, robust_nested_folds.csv,
        robust_nested_procedure.csv, robust_search_budget.csv, robust_feature_checks.csv
        reports/robustness_results.json, reports/figures/robust_nested_vs_flat.png

Runtime: about 1.7 hours with CHURN_N_JOBS=1 (the SVM nested search is the slowest).
"""
import argparse
import hashlib
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import loguniform
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import cv_splitter, load_split
from src.metrics import METRIC_NAMES, build_scorers, get_score, recall_at_precision_floor
from src.models import (MODEL_NAMES, SEARCH_SPACES, STRATEGIES, STRATEGY_LABELS, build_pipeline,
                        supports, variant_name)
from src.selection import select_from_frozen
from src.utils import release_workers, with_retry

INNER_FOLDS = 3
INNER_ITER = 12
BUDGET_ITER = 60
BUDGET_VARIANTS = [("XGBoost", "none"), ("XGBoost", "class_weight"), ("Random Forest", "none")]
INNER_METRICS = ("recall_at_floor", "pr_auc", "roc_auc")


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def signature(*parts) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def cached(cache_dir, key: str, sig: str, compute, fresh: bool):
    """Return the cached result for `key` if its signature matches, otherwise compute and cache it."""
    path = cache_dir / f"{key}.joblib".lower().replace(" ", "_").replace("|", "").replace("+", "plus")
    if path.exists() and not fresh:
        hit = joblib.load(path)
        if hit.get("signature") == sig:
            return hit["result"], True
    result = compute()
    joblib.dump({"signature": sig, "result": result}, path)
    return result, False


def describe_space(space: dict):
    def describe(dist):
        if hasattr(dist, "dist"):
            return dist.dist.name, dist.args, sorted(dist.kwds.items())
        return list(dist)
    return sorted((k, describe(v)) for k, v in space.items())


def clean_params(params: dict) -> dict:
    return {p.replace("clf__", ""): (v.item() if isinstance(v, np.generic) else v) for p, v in params.items()}


# ---------------------------------------------------------------------------
# 1. Nested cross-validation (strategy chosen inside the inner loop)
# ---------------------------------------------------------------------------
def nested_cv(model: str, X, y, floor: float, spw: float) -> dict:
    """Outer 5 folds (stage 03 folds) x inner 3-fold search over strategies and settings."""
    outer = list(cv_splitter().split(X, y))
    scorers = {k: v for k, v in build_scorers(floor).items() if k in INNER_METRICS}
    folds = []
    for k, (tr, va) in enumerate(outer, start=1):
        X_tr, y_tr, X_va, y_va = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
        inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE + k)
        best = None
        for strategy in STRATEGIES:
            if not supports(model, strategy):
                continue

            def search_with(n_jobs, strategy=strategy):
                search = RandomizedSearchCV(
                    build_pipeline(model, strategy, scale_pos_weight=spw),
                    param_distributions=SEARCH_SPACES[model], n_iter=INNER_ITER,
                    scoring=scorers, refit="recall_at_floor", cv=inner, n_jobs=n_jobs,
                    random_state=config.RANDOM_STATE + k, error_score="raise")
                return search.fit(X_tr, y_tr)

            search = with_retry(search_with, f"{model} | {strategy} outer fold {k}")
            i = search.best_index_
            inner_scores = {m: float(search.cv_results_[f"mean_test_{m}"][i]) for m in INNER_METRICS}
            if best is None or inner_scores["recall_at_floor"] > best["inner"]["recall_at_floor"]:
                best = {"strategy": strategy, "inner": inner_scores, "estimator": search.best_estimator_,
                        "params": clean_params(search.best_params_)}
            release_workers()
        score = get_score(best["estimator"], X_va)
        folds.append({
            "fold": k, "strategy": best["strategy"],
            "inner_recall_at_floor": best["inner"]["recall_at_floor"],
            "inner_pr_auc": best["inner"]["pr_auc"], "inner_roc_auc": best["inner"]["roc_auc"],
            "outer_recall_at_floor": recall_at_precision_floor(y_va, score, floor),
            "outer_pr_auc": float(average_precision_score(y_va, score)),
            "outer_roc_auc": float(roc_auc_score(y_va, score)),
            "params": best["params"],
        })
    return {"folds": folds}


# ---------------------------------------------------------------------------
# 2 and 3. Plain random search on the stage 03 folds
# ---------------------------------------------------------------------------
def flat_search(pipeline, space: dict, n_iter: int, X, y, floor: float) -> dict:
    """Random search on the stage 03 folds; returns mean/SD of each metric for the best candidate."""
    folds = cv_splitter()

    def search_with(n_jobs):
        search = RandomizedSearchCV(pipeline, param_distributions=space, n_iter=n_iter,
                                    scoring=build_scorers(floor), refit="recall_at_floor", cv=folds,
                                    n_jobs=n_jobs, random_state=config.RANDOM_STATE, error_score="raise")
        return search.fit(X, y)

    search = with_retry(search_with, "search")
    best, res = search.best_index_, search.cv_results_
    out = {"n_iter": n_iter, "params": clean_params(search.best_params_)}
    for m in METRIC_NAMES:
        vals = np.array([res[f"split{k}_test_{m}"][best] for k in range(config.N_FOLDS)])
        out[f"{m}_mean"], out[f"{m}_std"] = float(vals.mean()), float(vals.std(ddof=1))
        if m == "recall_at_floor":
            out["recall_at_floor_folds"] = vals.tolist()
    release_workers()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Robustness checks of the model comparison (training data only).")
    parser.add_argument("--fresh", action="store_true", help="ignore cached results")
    args = parser.parse_args()
    plots.apply_style()

    frozen = json.loads(config.FROZEN_CRITERIA_PATH.read_text(encoding="utf-8"))
    floor = frozen["precision_floor"]
    X_all, _, y, _ = load_split()  # the test part is deliberately ignored
    X = X_all[config.FEATURES]
    spw = float((y == 0).sum() / (y == 1).sum())
    cv = pd.read_csv(config.CV_RESULTS_PATH)
    fold_scores = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")
    tuned = cv[cv.model.isin(MODEL_NAMES)]
    best_per_model = tuned.loc[tuned.groupby("model").recall_at_floor_mean.idxmax()]
    best_per_model = best_per_model.sort_values("recall_at_floor_mean", ascending=False)
    selected = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8"))["selected_variant"]
    best_params = json.loads(config.BEST_PARAMS_PATH.read_text(encoding="utf-8"))

    cache_dir = config.MODELS_DIR / "robustness_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_sig = (floor, config.RANDOM_STATE, config.N_FOLDS, len(X), int(np.asarray(X.index).sum()),
                config.FEATURES, "v2-scale-before-smote")

    # ---------------------------------------------------------------- 1
    print(f"1. Nested cross-validation (outer 5 folds; inner 3 folds x {INNER_ITER} candidates "
          "per imbalance strategy)", flush=True)
    nested_rows, nested_fold_rows = [], []
    for r in best_per_model.itertuples():
        t0 = time.time()
        strategies = [s for s in STRATEGIES if supports(r.model, s)]
        sig = signature("nested-v2", r.model, describe_space(SEARCH_SPACES[r.model]), strategies,
                        [sorted((k, v) for k, v in build_pipeline(r.model, s, scale_pos_weight=spw)
                                .get_params().items() if not hasattr(v, "get_params")) for s in strategies],
                        INNER_FOLDS, INNER_ITER, data_sig)
        res, hit = cached(cache_dir, f"nested_{r.model}", sig,
                          lambda: nested_cv(r.model, X, y, floor, spw), args.fresh)
        outer = np.array([f["outer_recall_at_floor"] for f in res["folds"]])
        nested_rows.append({
            "model": r.model, "flat_best_variant": r.variant,
            "flat_cv_mean": r.recall_at_floor_mean, "flat_cv_std": r.recall_at_floor_std,
            "nested_mean": outer.mean(), "nested_std": outer.std(ddof=1),
            "optimism": r.recall_at_floor_mean - outer.mean(),
            "nested_pr_auc": np.mean([f["outer_pr_auc"] for f in res["folds"]]),
            "nested_roc_auc": np.mean([f["outer_roc_auc"] for f in res["folds"]]),
            "strategies_chosen": ", ".join(STRATEGY_LABELS[f["strategy"]] for f in res["folds"]),
        })
        for f in res["folds"]:
            nested_fold_rows.append({"model": r.model, **{k: v for k, v in f.items() if k != "params"},
                                     "params": json.dumps(f["params"])})
        print(f"   {r.model:<22} flat {r.recall_at_floor_mean:.3f} | nested {outer.mean():.3f} "
              f"+/- {outer.std(ddof=1):.3f} | {'cached' if hit else f'{time.time() - t0:.0f}s'}", flush=True)
    nested = pd.DataFrame(nested_rows).sort_values("nested_mean", ascending=False)
    nested_folds = pd.DataFrame(nested_fold_rows)
    nested.to_csv(config.TABLES_DIR / "robust_nested_cv.csv", index=False)
    nested_folds.to_csv(config.TABLES_DIR / "robust_nested_folds.csv", index=False)

    # The whole procedure: in each outer fold apply the frozen selection rule to the
    # INNER scores and score the chosen model on the outer fold.
    proc = []
    for k, block in nested_folds.groupby("fold"):
        inner_table = pd.DataFrame({
            "variant": block.model.values, "model": block.model.values,
            "recall_at_floor_mean": block.inner_recall_at_floor.values,
            "roc_auc_mean": block.inner_roc_auc.values, "pr_auc_mean": block.inner_pr_auc.values,
        })
        chosen, _ = select_from_frozen(inner_table, frozen)
        pick = block[block.model == chosen["model"]].iloc[0]
        top_inner = block.loc[block.inner_recall_at_floor.idxmax()]
        lr = block[block.model == "Logistic Regression"].iloc[0]
        proc.append({"fold": k, "chosen_model": pick.model, "chosen_strategy": STRATEGY_LABELS[pick.strategy],
                     "auc_targets_met": bool(chosen["auc_targets_met"]),
                     "chosen_inner_score": pick.inner_recall_at_floor,
                     "chosen_outer_score": pick.outer_recall_at_floor,
                     "best_inner_model": top_inner.model,
                     "best_inner_outer_score": top_inner.outer_recall_at_floor,
                     "lr_outer_score": lr.outer_recall_at_floor})
    proc = pd.DataFrame(proc)
    proc.to_csv(config.TABLES_DIR / "robust_nested_procedure.csv", index=False)
    print(proc.round(3).to_string(index=False), flush=True)

    # ---------------------------------------------------------------- 2
    print(f"2. Search budget: {BUDGET_ITER} candidates", flush=True)
    budget_rows = []
    for model, strategy in BUDGET_VARIANTS:
        name = variant_name(model, strategy)
        r = tuned[tuned.variant == name].iloc[0]
        pipe = build_pipeline(model, strategy, scale_pos_weight=spw)
        sig = signature("budget-v2", model, strategy, describe_space(SEARCH_SPACES[model]), BUDGET_ITER, data_sig)
        t0 = time.time()
        res, hit = cached(cache_dir, f"budget_{model}_{strategy}", sig,
                          lambda: flat_search(pipe, SEARCH_SPACES[model], BUDGET_ITER, X, y, floor), args.fresh)
        n_stage3 = config.N_ITER_BY_MODEL[model]
        budget_rows.append({"variant": name, "n_iter": n_stage3,
                            "recall_at_floor_mean": r.recall_at_floor_mean, "recall_at_floor_std": r.recall_at_floor_std,
                            "pr_auc_mean": r.pr_auc_mean, "roc_auc_mean": r.roc_auc_mean,
                            "params": json.dumps(best_params[name]["params"])})
        budget_rows.append({"variant": name, "n_iter": BUDGET_ITER,
                            "recall_at_floor_mean": res["recall_at_floor_mean"],
                            "recall_at_floor_std": res["recall_at_floor_std"],
                            "pr_auc_mean": res["pr_auc_mean"], "roc_auc_mean": res["roc_auc_mean"],
                            "params": json.dumps(res["params"])})
        print(f"   {name:<40} {n_stage3} candidates {r.recall_at_floor_mean:.3f} | {BUDGET_ITER} candidates "
              f"{res['recall_at_floor_mean']:.3f} | {'cached' if hit else f'{time.time() - t0:.0f}s'}", flush=True)
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(config.TABLES_DIR / "robust_search_budget.csv", index=False)

    # ---------------------------------------------------------------- 3
    sel_spec = best_params[selected]
    sel_model, sel_strategy = sel_spec["model"], sel_spec["strategy"]
    print(f"3. Attribute checks on the selected variant ({selected})", flush=True)
    space = SEARCH_SPACES[sel_model]
    checks = [
        ("+ Monthly Charges", space, config.NUMERIC_FEATURES + ["Monthly Charges"], config.CATEGORICAL_FEATURES),
        ("Without Total Charges", space, [c for c in config.NUMERIC_FEATURES if c != "Total Charges"],
         config.CATEGORICAL_FEATURES),
    ]
    if sel_model == "Logistic Regression":
        checks.append(("L2 penalty only", {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l2"]},
                       config.NUMERIC_FEATURES, config.CATEGORICAL_FEATURES))
    sel_folds = fold_scores[fold_scores.variant == selected].sort_values("fold").recall_at_floor.to_numpy()
    sel_row = cv[cv.variant == selected].iloc[0]
    feat_rows = [{"setting": f"Selected model ({selected})", "attributes": len(config.FEATURES),
                  "recall_at_floor_mean": sel_row.recall_at_floor_mean,
                  "recall_at_floor_std": sel_row.recall_at_floor_std, "pr_auc_mean": sel_row.pr_auc_mean,
                  "roc_auc_mean": sel_row.roc_auc_mean, "paired_diff_mean": 0.0, "paired_diff_std": 0.0,
                  "params": json.dumps(sel_spec["params"])}]
    n_iter = config.N_ITER_BY_MODEL[sel_model]
    for label, sp, numeric, categorical in checks:
        pipe = build_pipeline(sel_model, sel_strategy, scale_pos_weight=spw, numeric=numeric, categorical=categorical)
        cols = numeric + categorical
        sig = signature("feature-v2", label, sel_model, sel_strategy, describe_space(sp), cols, n_iter, data_sig)
        t0 = time.time()
        res, hit = cached(cache_dir, f"feature_{label}", sig,
                          lambda: flat_search(pipe, sp, n_iter, X_all[cols], y, floor), args.fresh)
        diff = np.array(res["recall_at_floor_folds"]) - sel_folds
        feat_rows.append({"setting": label, "attributes": len(cols),
                          "recall_at_floor_mean": res["recall_at_floor_mean"],
                          "recall_at_floor_std": res["recall_at_floor_std"], "pr_auc_mean": res["pr_auc_mean"],
                          "roc_auc_mean": res["roc_auc_mean"], "paired_diff_mean": diff.mean(),
                          "paired_diff_std": diff.std(ddof=1), "params": json.dumps(res["params"])})
        print(f"   {label:<28} recall@floor {res['recall_at_floor_mean']:.3f} | paired diff vs selected "
              f"{diff.mean():+.3f} (SD {diff.std(ddof=1):.3f}) | "
              f"{'cached' if hit else f'{time.time() - t0:.0f}s'}", flush=True)
    feat_table = pd.DataFrame(feat_rows)
    feat_table.to_csv(config.TABLES_DIR / "robust_feature_checks.csv", index=False)

    # ---------------------------------------------------------------- summary
    lr_nested = nested.set_index("model").loc["Logistic Regression"]
    best_other = nested[nested.model != "Logistic Regression"].iloc[0]
    summary = {
        "note": "Training data only; does not change the final model or its test result.",
        "inner_iter": INNER_ITER, "inner_folds": INNER_FOLDS,
        "nested_top_model": nested.iloc[0]["model"],
        "nested_lr_mean": float(lr_nested.nested_mean), "nested_lr_std": float(lr_nested.nested_std),
        "nested_best_other_model": best_other.model, "nested_best_other_mean": float(best_other.nested_mean),
        "nested_best_other_minus_lr": float(best_other.nested_mean - lr_nested.nested_mean),
        "mean_optimism": float(nested.optimism.mean()),
        "procedure_mean": float(proc.chosen_outer_score.mean()),
        "procedure_std": float(proc.chosen_outer_score.std(ddof=1)),
        "procedure_choices": proc.chosen_model.value_counts().to_dict(),
        "procedure_lr_mean": float(proc.lr_outer_score.mean()),
        "margin": frozen["min_improvement_margin"],
        "budget_iter": BUDGET_ITER,
        "budget_gain": {variant_name(m, s): float(
            budget[(budget.variant == variant_name(m, s)) & (budget.n_iter == BUDGET_ITER)].recall_at_floor_mean.iloc[0]
            - budget[(budget.variant == variant_name(m, s)) & (budget.n_iter != BUDGET_ITER)].recall_at_floor_mean.iloc[0])
            for m, s in BUDGET_VARIANTS},
        "feature_checks": {r.setting: float(r.paired_diff_mean) for r in feat_table.iloc[1:].itertuples()},
        "feature_checks_max_abs_paired_diff": float(feat_table.paired_diff_mean.abs().max()),
    }
    (config.REPORTS_DIR / "robustness_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))

    # ---------------------------------------------------------------- figure
    order = nested.sort_values("nested_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, r in order.iterrows():
        color = plots.MODEL_COLORS.get(r.model, plots.NEUTRAL)
        ax.errorbar(r.flat_cv_mean, i + 0.14, xerr=r.flat_cv_std, fmt="o", mfc="white", color=color, capsize=3)
        ax.errorbar(r.nested_mean, i - 0.14, xerr=r.nested_std, fmt="o", color=color, capsize=3)
    # Legend in neutral grey so it does not look like one of the models.
    handles = [Line2D([], [], marker="o", ls="", mfc="white", color=plots.NEUTRAL,
                      label="Stage 03 CV (tuned and scored on the same folds)"),
               Line2D([], [], marker="o", ls="", color=plots.NEUTRAL, label="Nested CV (held-out outer folds)")]
    ax.set_yticks(range(len(order)), order.model)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(f"Recall at {floor:.0%} precision (mean ± 1 SD over 5 folds)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5,
              frameon=False)
    ax.set_title("Stage 03 CV versus nested CV (best of the three strategies per model)", pad=26)
    plots.save(fig, "robust_nested_vs_flat")


if __name__ == "__main__":
    main()
