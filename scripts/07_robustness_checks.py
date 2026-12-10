"""
Stage 7 - Robustness checks of the model comparison (training data only).

These checks were added AFTER the single test evaluation (stage 04). They do not
change the frozen selection rule, the final model or its test result; they only
ask whether the conclusion "no model clearly beats Logistic Regression" holds up.
The test set is not read here.

1. Nested cross-validation. Stage 03 tunes and scores each variant on the same five
   folds, so its best scores are slightly optimistic (the tuning saw those folds).
   Here every outer fold is held out completely: the random search (20 candidates,
   3 inner folds) runs on the other four folds only, and the tuned model is scored
   on the held-out fold. Done for the best imbalance strategy of each of the 6 models.
   The same loop also scores the whole procedure "tune all six, keep the one with the
   best inner score", which is the honest estimate of choosing a model this way.
2. Search budget. XGBoost and Random Forest have larger search spaces than Logistic
   Regression, so 20 random candidates may under-tune them. They are re-tuned with
   60 candidates on the stage 03 folds (the first 20 candidates are the same ones).
3. Logistic Regression and collinearity. The selected model is an L1-penalised LR
   with weak regularisation, and Total / Monthly Charges are nearly redundant with
   tenure and the services. We re-tune LR with an L2 penalty only, and without Total
   Charges or Monthly Charges, to see whether the score depends on these choices.

Every unit is cached in models/robustness_cache/, so an interrupted run resumes.

Input : models/train_test_split.json, reports/frozen_criteria.json,
        reports/tables/cv_model_comparison.csv, cv_fold_scores.csv
Output: reports/tables/robust_nested_cv.csv, robust_nested_folds.csv,
        robust_nested_procedure.csv, robust_search_budget.csv, robust_lr_variants.csv
        reports/robustness_results.json, reports/figures/robust_nested_vs_flat.png

Runtime: about 60-90 minutes with CHURN_N_JOBS=1 (the SVM nested search is the slowest).
"""
import argparse
import hashlib
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import loguniform
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import cv_splitter, load_split
from src.metrics import METRIC_NAMES, build_scorers, get_score, recall_at_precision_floor
from src.models import MODEL_NAMES, SEARCH_SPACES, STRATEGY_LABELS, build_pipeline, variant_name
from src.utils import release_workers, with_retry

INNER_FOLDS = 3
BUDGET_ITER = 60
BUDGET_MODELS = ["XGBoost", "Random Forest"]
LABEL_TO_KEY = {v: k for k, v in STRATEGY_LABELS.items()}


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------
def signature(*parts) -> str:
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def cached(cache_dir, key: str, sig: str, compute, fresh: bool):
    """Return the cached result for `key` if its signature matches, otherwise compute and cache it."""
    path = cache_dir / f"{key}.joblib".lower().replace(" ", "_").replace("|", "").replace("__", "_")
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


# ---------------------------------------------------------------------------
# 1. Nested cross-validation
# ---------------------------------------------------------------------------
def nested_cv(model: str, strategy: str, X, y, floor: float, spw: float) -> dict:
    """Outer 5 folds (stage 03 folds) x inner 3-fold random search; returns per-fold results."""
    outer = list(cv_splitter().split(X, y))
    inner = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    scorer = build_scorers(floor)["recall_at_floor"]
    folds = []
    for k, (tr, va) in enumerate(outer, start=1):
        X_tr, y_tr, X_va, y_va = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]

        def search_with(n_jobs):
            search = RandomizedSearchCV(
                build_pipeline(model, strategy, scale_pos_weight=spw),
                param_distributions=SEARCH_SPACES[model], n_iter=config.N_ITER_SEARCH,
                scoring=scorer, refit=True, cv=inner, n_jobs=n_jobs,
                random_state=config.RANDOM_STATE, error_score="raise")
            return search.fit(X_tr, y_tr)

        search = with_retry(search_with, f"{model} outer fold {k}")
        score = get_score(search.best_estimator_, X_va)
        folds.append({
            "fold": k,
            "inner_best_recall_at_floor": float(search.best_score_),
            "outer_recall_at_floor": recall_at_precision_floor(y_va, score, floor),
            "outer_pr_auc": float(average_precision_score(y_va, score)),
            "outer_roc_auc": float(roc_auc_score(y_va, score)),
            "params": {p.replace("clf__", ""): (v.item() if isinstance(v, np.generic) else v)
                       for p, v in search.best_params_.items()},
        })
        release_workers()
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
    out = {"n_iter": n_iter,
           "params": {p.replace("clf__", ""): (v.item() if isinstance(v, np.generic) else v)
                      for p, v in search.best_params_.items()}}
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

    floor = json.loads(config.FROZEN_CRITERIA_PATH.read_text())["precision_floor"]
    X, _, y, _ = load_split()  # the test part is deliberately ignored
    spw = float((y == 0).sum() / (y == 1).sum())
    cv = pd.read_csv(config.CV_RESULTS_PATH)
    fold_scores = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")
    tuned = cv[cv.model.isin(MODEL_NAMES)]
    best_per_model = tuned.loc[tuned.groupby("model").recall_at_floor_mean.idxmax()]
    best_per_model = best_per_model.sort_values("recall_at_floor_mean", ascending=False)
    selected = json.loads(config.TEST_RESULTS_PATH.read_text())["selected_variant"]

    cache_dir = config.MODELS_DIR / "robustness_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_sig = (floor, config.RANDOM_STATE, config.N_FOLDS, config.N_ITER_SEARCH, len(X), int(np.asarray(X.index).sum()))

    # ---------------------------------------------------------------- 1
    print("1. Nested cross-validation (outer 5 folds, inner 3-fold random search)", flush=True)
    nested_rows, nested_fold_rows = [], []
    for r in best_per_model.itertuples():
        strategy = r.strategy_key
        t0 = time.time()
        pipe = build_pipeline(r.model, strategy, scale_pos_weight=spw)
        sig = signature("nested", r.model, strategy, describe_space(SEARCH_SPACES[r.model]),
                        sorted((k, v) for k, v in pipe.get_params().items() if not hasattr(v, "get_params")),
                        INNER_FOLDS, data_sig)
        res, hit = cached(cache_dir, f"nested_{r.model}_{strategy}", sig,
                          lambda: nested_cv(r.model, strategy, X, y, floor, spw), args.fresh)
        outer = np.array([f["outer_recall_at_floor"] for f in res["folds"]])
        nested_rows.append({
            "model": r.model, "variant": r.variant,
            "flat_cv_mean": r.recall_at_floor_mean, "flat_cv_std": r.recall_at_floor_std,
            "nested_mean": outer.mean(), "nested_std": outer.std(ddof=1),
            "optimism": r.recall_at_floor_mean - outer.mean(),
            "nested_pr_auc": np.mean([f["outer_pr_auc"] for f in res["folds"]]),
            "nested_roc_auc": np.mean([f["outer_roc_auc"] for f in res["folds"]]),
        })
        for f in res["folds"]:
            nested_fold_rows.append({"model": r.model, "variant": r.variant,
                                     **{k: v for k, v in f.items() if k != "params"},
                                     "params": json.dumps(f["params"])})
        print(f"   {r.variant:<40} flat {r.recall_at_floor_mean:.3f} | nested {outer.mean():.3f} "
              f"+/- {outer.std(ddof=1):.3f} | {'cached' if hit else f'{time.time() - t0:.0f}s'}", flush=True)
    nested = pd.DataFrame(nested_rows).sort_values("nested_mean", ascending=False)
    nested_folds = pd.DataFrame(nested_fold_rows)
    nested.to_csv(config.TABLES_DIR / "robust_nested_cv.csv", index=False)
    nested_folds.to_csv(config.TABLES_DIR / "robust_nested_folds.csv", index=False)

    # The whole procedure: in each outer fold keep the model with the best INNER score.
    proc = []
    for k, block in nested_folds.groupby("fold"):
        pick = block.loc[block.inner_best_recall_at_floor.idxmax()]
        lr = block[block.model == "Logistic Regression"].iloc[0]
        proc.append({"fold": k, "chosen_model": pick.model,
                     "chosen_inner_score": pick.inner_best_recall_at_floor,
                     "chosen_outer_score": pick.outer_recall_at_floor,
                     "lr_outer_score": lr.outer_recall_at_floor})
    proc = pd.DataFrame(proc)
    proc.to_csv(config.TABLES_DIR / "robust_nested_procedure.csv", index=False)

    # ---------------------------------------------------------------- 2
    print(f"2. Search budget: {BUDGET_ITER} candidates for {', '.join(BUDGET_MODELS)}", flush=True)
    budget_rows = []
    for model in BUDGET_MODELS:
        r = best_per_model[best_per_model.model == model].iloc[0]
        pipe = build_pipeline(model, r.strategy_key, scale_pos_weight=spw)
        sig = signature("budget", model, r.strategy_key, describe_space(SEARCH_SPACES[model]),
                        BUDGET_ITER, data_sig)
        t0 = time.time()
        res, hit = cached(cache_dir, f"budget_{model}_{r.strategy_key}", sig,
                          lambda: flat_search(pipe, SEARCH_SPACES[model], BUDGET_ITER, X, y, floor), args.fresh)
        budget_rows.append({"variant": r.variant, "n_iter": config.N_ITER_SEARCH,
                            "recall_at_floor_mean": r.recall_at_floor_mean, "recall_at_floor_std": r.recall_at_floor_std,
                            "pr_auc_mean": r.pr_auc_mean, "roc_auc_mean": r.roc_auc_mean, "params": ""})
        budget_rows.append({"variant": r.variant, "n_iter": BUDGET_ITER,
                            "recall_at_floor_mean": res["recall_at_floor_mean"],
                            "recall_at_floor_std": res["recall_at_floor_std"],
                            "pr_auc_mean": res["pr_auc_mean"], "roc_auc_mean": res["roc_auc_mean"],
                            "params": json.dumps(res["params"])})
        print(f"   {r.variant:<40} 20 candidates {r.recall_at_floor_mean:.3f} | {BUDGET_ITER} candidates "
              f"{res['recall_at_floor_mean']:.3f} | {'cached' if hit else f'{time.time() - t0:.0f}s'}", flush=True)
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(config.TABLES_DIR / "robust_search_budget.csv", index=False)

    # ---------------------------------------------------------------- 3
    print("3. Logistic Regression: penalty and collinear attributes", flush=True)
    lr_space = SEARCH_SPACES["Logistic Regression"]
    l2_space = {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l2"]}
    numeric_all = config.NUMERIC_FEATURES
    settings = [
        ("L2 penalty only", l2_space, numeric_all),
        ("Without Total Charges", lr_space, [c for c in numeric_all if c != "Total Charges"]),
        ("Without Monthly Charges", lr_space, [c for c in numeric_all if c != "Monthly Charges"]),
    ]
    sel_folds = fold_scores[fold_scores.variant == selected].sort_values("fold").recall_at_floor.to_numpy()
    sel_row = cv[cv.variant == selected].iloc[0]
    lr_rows = [{"setting": f"Selected model ({selected})", "recall_at_floor_mean": sel_row.recall_at_floor_mean,
                "recall_at_floor_std": sel_row.recall_at_floor_std, "pr_auc_mean": sel_row.pr_auc_mean,
                "roc_auc_mean": sel_row.roc_auc_mean, "paired_diff_mean": 0.0, "paired_diff_std": 0.0,
                "params": json.dumps(json.loads(config.BEST_PARAMS_PATH.read_text())[selected]["params"])}]
    for label, space, numeric in settings:
        pipe = build_pipeline("Logistic Regression", LABEL_TO_KEY[selected.split(" | ")[1]], numeric=numeric)
        sig = signature("lr", label, describe_space(space), numeric, data_sig)
        res, hit = cached(cache_dir, f"lr_{label}", sig,
                          lambda: flat_search(pipe, space, config.N_ITER_SEARCH, X, y, floor), args.fresh)
        diff = np.array(res["recall_at_floor_folds"]) - sel_folds
        lr_rows.append({"setting": label, "recall_at_floor_mean": res["recall_at_floor_mean"],
                        "recall_at_floor_std": res["recall_at_floor_std"], "pr_auc_mean": res["pr_auc_mean"],
                        "roc_auc_mean": res["roc_auc_mean"], "paired_diff_mean": diff.mean(),
                        "paired_diff_std": diff.std(ddof=1), "params": json.dumps(res["params"])})
        print(f"   {label:<40} recall@floor {res['recall_at_floor_mean']:.3f} | paired diff vs selected "
              f"{diff.mean():+.3f} (SD {diff.std(ddof=1):.3f}){' | cached' if hit else ''}", flush=True)
    lr_table = pd.DataFrame(lr_rows)
    lr_table.to_csv(config.TABLES_DIR / "robust_lr_variants.csv", index=False)

    # ---------------------------------------------------------------- summary
    lr_nested = nested.set_index("model").loc["Logistic Regression"]
    best_other = nested[nested.model != "Logistic Regression"].iloc[0]
    summary = {
        "note": "Training data only; added after the single test evaluation; does not change the final model.",
        "nested_top_model": nested.iloc[0]["model"],
        "nested_lr_mean": float(lr_nested.nested_mean), "nested_lr_std": float(lr_nested.nested_std),
        "nested_best_other_model": best_other.model, "nested_best_other_mean": float(best_other.nested_mean),
        "nested_best_other_minus_lr": float(best_other.nested_mean - lr_nested.nested_mean),
        "mean_optimism": float(nested.optimism.mean()),
        "procedure_mean": float(proc.chosen_outer_score.mean()), "procedure_std": float(proc.chosen_outer_score.std(ddof=1)),
        "procedure_choices": proc.chosen_model.value_counts().to_dict(),
        "margin": json.loads(config.FROZEN_CRITERIA_PATH.read_text())["min_improvement_margin"],
        "budget_gain": {m: float(budget[(budget.variant.str.startswith(m)) & (budget.n_iter == BUDGET_ITER)].recall_at_floor_mean.iloc[0]
                                 - budget[(budget.variant.str.startswith(m)) & (budget.n_iter == config.N_ITER_SEARCH)].recall_at_floor_mean.iloc[0])
                        for m in BUDGET_MODELS},
        "lr_variants_max_abs_paired_diff": float(lr_table.paired_diff_mean.abs().max()),
    }
    (config.REPORTS_DIR / "robustness_results.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    # ---------------------------------------------------------------- figure
    order = nested.sort_values("nested_mean").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, r in order.iterrows():
        color = plots.MODEL_COLORS.get(r.model, plots.NEUTRAL)
        ax.errorbar(r.flat_cv_mean, i + 0.14, xerr=r.flat_cv_std, fmt="o", mfc="white", color=color, capsize=3)
        ax.errorbar(r.nested_mean, i - 0.14, xerr=r.nested_std, fmt="o", color=color, capsize=3)
    # Legend in neutral grey so it does not look like one of the models.
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", mfc="white", color=plots.NEUTRAL,
                      label="Stage 03 CV (tuned and scored on the same folds)"),
               Line2D([], [], marker="o", ls="", color=plots.NEUTRAL, label="Nested CV (held-out outer folds)")]
    ax.set_yticks(range(len(order)), order.model)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel(f"Recall at {floor:.0%} precision (mean ± 1 SD over 5 folds)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8.5,
              frameon=False)
    ax.set_title("Stage 03 CV versus nested CV (best variant per model)", pad=26)
    plots.save(fig, "robust_nested_vs_flat")


if __name__ == "__main__":
    main()
