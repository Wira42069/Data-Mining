"""
Stage 4 - Evaluation: apply the frozen selection rule, calibrate, and test ONCE.

  1. Pick the final variant with the rule frozen in stage 02 (cross-validation
     scores only - the test set plays no part in the choice).
  2. Refit it on the whole training set.
  3. Calibrate its scores with Platt scaling fitted on out-of-fold training
     scores, and freeze the "High risk" threshold where out-of-fold precision
     reaches the 70% floor.
  4. Score the untouched test set a single time; report bootstrap 95% CIs,
     confusion matrix, calibration, cumulative gains and a subgroup check.

Input : stage 02/03 outputs
Output: models/final_model.joblib, reports/test_results.json,
        reports/tables/test_subgroups.csv, test_gains.csv, selection.csv
        reports/figures/test_*.png
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.model_selection import cross_val_predict, cross_validate

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import cv_splitter, load_split
from src.final_model import ChurnRiskModel, fit_calibrator
from src.metrics import bootstrap_ci, build_scorers, point_metrics, threshold_at_precision_floor
from src.models import MODEL_NAMES, build_lr_benchmark, build_pipeline
from src.utils import release_workers


# ---------------------------------------------------------------------------
# 1. Selection (CV only)
# ---------------------------------------------------------------------------
def select_variant(cv: pd.DataFrame, frozen: dict) -> tuple[pd.Series, pd.DataFrame]:
    tuned = cv[cv["model"].isin(MODEL_NAMES)].copy()
    tuned = tuned.sort_values("recall_at_floor_mean", ascending=False).reset_index(drop=True)
    top = tuned.iloc[0]
    margin = frozen["min_improvement_margin"]
    tuned["within_margin_of_top"] = tuned["recall_at_floor_mean"] >= top["recall_at_floor_mean"] - margin
    tuned["interpretability_rank"] = tuned["model"].map(
        {m: i for i, m in enumerate(config.INTERPRETABILITY_ORDER)})
    candidates = tuned[tuned["within_margin_of_top"]].sort_values(
        ["interpretability_rank", "recall_at_floor_mean"], ascending=[True, False])
    chosen = candidates.iloc[0]
    tuned["selected"] = tuned["variant"] == chosen["variant"]
    return chosen, tuned


def feature_options(X: pd.DataFrame) -> dict:
    """Allowed values for the demo form, taken from the training data."""
    opts = {}
    for c in config.CATEGORICAL_FEATURES:
        opts[c] = sorted(X[c].unique().tolist())
    for c in config.NUMERIC_FEATURES:
        opts[c] = {"min": float(X[c].min()), "max": float(X[c].max()), "median": float(X[c].median())}
    return opts


def main() -> None:
    plots.apply_style()
    with open(config.FROZEN_CRITERIA_PATH) as f:
        frozen = json.load(f)
    floor = frozen["precision_floor"]
    cv = pd.read_csv(config.CV_RESULTS_PATH)
    with open(config.BEST_PARAMS_PATH) as f:
        best_params = json.load(f)

    chosen, ranking = select_variant(cv, frozen)
    ranking.to_csv(config.TABLES_DIR / "selection.csv", index=False)
    top = ranking.iloc[0]
    lr_mean = frozen["lr_benchmark_recall_at_floor_cv_mean"]
    margin = frozen["min_improvement_margin"]
    print(f"Top variant by CV: {top['variant']} ({top['recall_at_floor_mean']:.3f})")
    print(f"Selected (frozen rule): {chosen['variant']} ({chosen['recall_at_floor_mean']:.3f})")

    X_train, X_test, y_train, y_test = load_split()

    # Paired fold-by-fold comparison with the LR benchmark (training folds only).
    # Both models are scored on the same five folds, so per-fold differences remove
    # the fold-to-fold noise that both share.
    lr_folds = cross_validate(build_lr_benchmark(), X_train, y_train, cv=cv_splitter(),
                              scoring={"r": build_scorers(floor)["recall_at_floor"]})["test_r"]
    fold_scores = pd.read_csv(config.TABLES_DIR / "cv_fold_scores.csv")
    by_variant = lambda v: fold_scores[fold_scores["variant"] == v].sort_values("fold")["recall_at_floor"].values
    paired = pd.DataFrame({"fold": range(1, config.N_FOLDS + 1), "lr_benchmark": lr_folds,
                           "top_variant": by_variant(top["variant"]), "selected": by_variant(chosen["variant"])})
    paired["top_minus_lr"] = paired["top_variant"] - paired["lr_benchmark"]
    paired["selected_minus_lr"] = paired["selected"] - paired["lr_benchmark"]
    paired.to_csv(config.TABLES_DIR / "paired_fold_comparison.csv", index=False)

    # ---------------------------------------------------------------------
    # 2. Refit on the full training set
    # ---------------------------------------------------------------------
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    spec = best_params[chosen["variant"]]
    pipeline = build_pipeline(spec["model"], spec["strategy"], scale_pos_weight=spw)
    pipeline.set_params(**{f"clf__{k}": v for k, v in spec["params"].items()})

    # ---------------------------------------------------------------------
    # 3. Calibration and threshold from out-of-fold training scores
    # ---------------------------------------------------------------------
    is_prob = hasattr(pipeline, "predict_proba")
    method = "predict_proba" if is_prob else "decision_function"
    oof_raw = cross_val_predict(pipeline, X_train, y_train, cv=cv_splitter(), method=method, n_jobs=config.N_JOBS)
    oof_raw = oof_raw[:, 1] if oof_raw.ndim == 2 else oof_raw
    release_workers()
    calibrator = fit_calibrator(oof_raw, y_train.values, is_prob)
    pipeline.fit(X_train, y_train)

    model = ChurnRiskModel(
        name=chosen["variant"], model_name=spec["model"], strategy=spec["strategy"],
        pipeline=pipeline, calibrator=calibrator, is_probability=is_prob,
        threshold_high=np.nan, threshold_medium=float(y_train.mean()),
        precision_floor=floor, params=spec["params"], feature_options=feature_options(X_train),
    )
    # Calibrated out-of-fold probabilities (same mapping the final model applies).
    oof_cal = model.calibrate_raw(oof_raw)
    model.threshold_high = threshold_at_precision_floor(y_train, oof_cal, floor)
    oof_flag_rate = float((oof_cal >= model.threshold_high).mean())
    print(f"High-risk threshold (calibrated probability) = {model.threshold_high:.3f}; "
          f"flags {oof_flag_rate:.1%} of training customers out-of-fold")
    joblib.dump(model, config.FINAL_MODEL_PATH)

    # ---------------------------------------------------------------------
    # 4. The single test-set evaluation
    # ---------------------------------------------------------------------
    p_test = model.predict_proba(X_test)
    y_true = y_test.values
    test = point_metrics(y_true, p_test, model.threshold_high, floor)
    ci = bootstrap_ci(y_true, p_test, model.threshold_high, floor)
    cm = confusion_matrix(y_true, (p_test >= model.threshold_high).astype(int))

    # Cumulative gains: what share of churners do we reach by calling the top k% riskiest?
    order = np.argsort(-p_test)
    captured = np.cumsum(y_true[order]) / y_true.sum()
    share = np.arange(1, len(order) + 1) / len(order)
    gains = pd.DataFrame({
        "top_share_contacted": [0.05, 0.10, 0.20, 0.30, 0.40, 0.50],
    })
    gains["customers_contacted"] = (gains["top_share_contacted"] * len(order)).round().astype(int)
    gains["churners_reached"] = [int(y_true[order][:n].sum()) for n in gains["customers_contacted"]]
    gains["share_of_churners_reached"] = gains["churners_reached"] / y_true.sum()
    gains["precision_in_contacted"] = gains["churners_reached"] / gains["customers_contacted"]
    gains["lift"] = gains["share_of_churners_reached"] / gains["top_share_contacted"]
    gains.to_csv(config.TABLES_DIR / "test_gains.csv", index=False)

    # Subgroup check for the demographic attributes (proposal section 3, data quality).
    sub_rows = []
    for col in config.SENSITIVE_FEATURES:
        for level in sorted(X_test[col].unique()):
            mask = (X_test[col] == level).values
            m = point_metrics(y_true[mask], p_test[mask], model.threshold_high, floor)
            sub_rows.append({
                "attribute": col, "group": level, "customers": m["customers"],
                "churn_rate": y_true[mask].mean(), "flagged": m["flagged"],
                "precision_at_threshold": m["precision_at_threshold"],
                "recall_at_threshold": m["recall_at_threshold"],
                "roc_auc": roc_auc_score(y_true[mask], p_test[mask]),
                "mean_predicted_risk": p_test[mask].mean(),
            })
    subgroups = pd.DataFrame(sub_rows)
    subgroups.to_csv(config.TABLES_DIR / "test_subgroups.csv", index=False)

    results = {
        "selected_variant": chosen["variant"],
        "top_cv_variant": top["variant"],
        "selection_reason": (
            "top CV score" if chosen["variant"] == top["variant"] else
            f"within {margin:.3f} of the top CV score and more interpretable than {top['variant']}"
        ),
        "params": spec["params"],
        "cv_recall_at_floor_selected": float(chosen["recall_at_floor_mean"]),
        "cv_recall_at_floor_selected_std": float(chosen["recall_at_floor_std"]),
        "cv_recall_at_floor_top": float(top["recall_at_floor_mean"]),
        "lr_benchmark_cv_recall_at_floor": lr_mean,
        "margin": margin,
        "gain_top_vs_lr": float(top["recall_at_floor_mean"] - lr_mean),
        "gain_selected_vs_lr": float(chosen["recall_at_floor_mean"] - lr_mean),
        "top_beats_lr_by_margin": bool(top["recall_at_floor_mean"] - lr_mean > margin),
        "top_beats_lr_by_fold_std": bool(top["recall_at_floor_mean"] - lr_mean > top["recall_at_floor_std"]),
        "paired_top_minus_lr_mean": float(paired["top_minus_lr"].mean()),
        "paired_top_minus_lr_std": float(paired["top_minus_lr"].std(ddof=1)),
        "paired_top_wins_folds": int((paired["top_minus_lr"] > 0).sum()),
        "selected_cv_roc_auc": float(chosen["roc_auc_mean"]),
        "selected_cv_pr_auc": float(chosen["pr_auc_mean"]),
        "roc_auc_target": frozen["roc_auc_target"],
        "pr_auc_target": frozen["pr_auc_target"],
        "threshold_high": model.threshold_high,
        "threshold_medium": model.threshold_medium,
        "oof_flag_rate": oof_flag_rate,
        "test": test,
        "test_ci95": ci,
        "confusion_matrix": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "test_mean_predicted_risk": float(p_test.mean()),
        "test_observed_churn_rate": float(y_true.mean()),
    }
    with open(config.TEST_RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: results[k] for k in ["test", "test_ci95", "confusion_matrix"]}, indent=2))

    # ---------------------------------------------------------------------
    # Figures
    # ---------------------------------------------------------------------
    # Confusion matrix at the frozen threshold
    fig, ax = plt.subplots(figsize=(4.8, 4))
    ax.imshow(cm, cmap=plt.cm.Blues, vmin=0, vmax=cm.max() * 1.15)
    labels = [["Correctly left alone", "Wasted offer"], ["Missed churner", "Caught churner"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.6 else plots.INK, fontsize=10)
    ax.set_xticks([0, 1], ["Not flagged", "Flagged"])
    ax.set_yticks([0, 1], ["Stayed", "Churned"])
    ax.set_xlabel("Model decision")
    ax.set_ylabel("What actually happened")
    ax.grid(False)
    ax.set_title(f"Test set, threshold {model.threshold_high:.2f}")
    plots.save(fig, "test_confusion_matrix")

    # PR curve on test with the operating point
    p, r, _ = precision_recall_curve(y_true, p_test)
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    color = plots.MODEL_COLORS[model.model_name]
    ax.plot(r, p, color=color, label=f"{model.name} (test)")
    ax.axhline(floor, color=plots.INK_2, linewidth=1)
    ax.text(0.99, floor + 0.015, f"Precision floor {floor:.0%}", color=plots.INK_2, fontsize=9, ha="right")
    ax.plot([test["recall_at_threshold"]], [test["precision_at_threshold"]], marker="o", markersize=9,
            color=color, markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Frozen threshold: precision {test['precision_at_threshold']:.0%}, "
                f"recall {test['recall_at_threshold']:.0%}",
                (test["recall_at_threshold"], test["precision_at_threshold"]),
                xytext=(0.05, 0.25), color=plots.INK,
                arrowprops=dict(arrowstyle="-", color=plots.INK_2, linewidth=1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="upper right")
    ax.set_title("Precision-recall on the held-out test set")
    plots.save(fig, "test_pr_curve")

    # Calibration (reliability) curve
    frac_pos, mean_pred = calibration_curve(y_true, p_test, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.plot([0, 1], [0, 1], color=plots.NEUTRAL, linewidth=1, label="Perfect calibration")
    ax.plot(mean_pred, frac_pos, color=color, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=1.5, label="Final model (test)")
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Observed churn rate")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    ax.set_title("Calibration on the test set")
    plots.save(fig, "test_calibration")

    # Cumulative gains
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(np.r_[0, share], np.r_[0, captured], color=color, label=model.name)
    ax.plot([0, 1], [0, 1], color=plots.NEUTRAL, linewidth=1, label="Random contact list")
    for _, g in gains[gains["top_share_contacted"].isin([0.1, 0.2, 0.3])].iterrows():
        ax.plot([g["top_share_contacted"]], [g["share_of_churners_reached"]], marker="o", markersize=8,
                color=color, markeredgecolor="white", markeredgewidth=2)
        ax.text(g["top_share_contacted"] + 0.015, g["share_of_churners_reached"] - 0.06,
                f"top {g['top_share_contacted']:.0%} → {g['share_of_churners_reached']:.0%} of churners",
                fontsize=9, color=plots.INK)
    ax.set_xlabel("Share of customers contacted (riskiest first)")
    ax.set_ylabel("Share of all churners reached")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    ax.set_title("Cumulative gains on the test set")
    plots.save(fig, "test_cumulative_gains")


if __name__ == "__main__":
    main()
