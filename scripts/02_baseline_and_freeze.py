"""
Stage 2 - Split the data, run the two baselines, and FREEZE the success criteria.

What happens here (proposal sections 4.2, 4.5 and 5):
  1. Stratified 80/20 train/test split (indices saved to models/train_test_split.json).
     The test set is not touched again until stage 04.
  2. The dummy baseline and the plain Logistic Regression benchmark are scored
     with stratified five-fold cross-validation on the TRAINING set only.
  3. Using Logistic Regression's out-of-fold predictions we check that the 70%
     precision floor is reachable and meaningful, then freeze:
       - the precision floor,
       - the minimum improvement margin over Logistic Regression,
       - the ROC-AUC and PR-AUC targets.
     They are written to reports/frozen_criteria.json BEFORE any other model is
     tuned. Re-running this script will not overwrite them unless you pass
     --refreeze.

The models use 16 of the 19 customer attributes (config.FEATURES); Monthly Charges,
Gender and Senior Citizen stay in the data for exploration, the demo's bill estimate
and the fairness checks (decision log #22).

Input : data/raw/Telco_customer_churn.xlsx
Output: models/train_test_split.json, reports/frozen_criteria.json,
        reports/tables/baseline_cv.csv, reports/tables/baseline_folds.csv,
        reports/tables/precision_floor_check.csv,
        reports/figures/baseline_pr_curve.png
"""
import argparse
import json
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import cross_val_predict, cross_validate

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import cv_splitter, load_dataset, make_split
from src.metrics import (METRIC_NAMES, build_scorers, recall_at_precision_floor,
                         threshold_at_precision_floor)
from src.models import build_dummy, build_lr_benchmark
from src.utils import release_workers, with_retry


def summarise(name: str, cv_out: dict) -> dict:
    row = {"model": name}
    for m in METRIC_NAMES:
        scores = cv_out[f"test_{m}"]
        row[f"{m}_mean"] = scores.mean()
        row[f"{m}_std"] = scores.std(ddof=1)
    return row


def main(refreeze: bool) -> None:
    plots.apply_style()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    if config.FROZEN_CRITERIA_PATH.exists() and not refreeze:
        print(f"Criteria already frozen in {config.FROZEN_CRITERIA_PATH}; not overwriting.")
        print("Pass --refreeze only if you deliberately want to reset the experiment.")
        return

    # 1. Split -------------------------------------------------------------
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = make_split(X, y)
    print(f"Train: {len(X_train):,} customers ({y_train.mean():.1%} churn) | "
          f"Test: {len(X_test):,} customers ({y_test.mean():.1%} churn)")

    # 2. Baselines on training folds ---------------------------------------
    X_fit = X_train[config.FEATURES]  # the 16 attributes the models use
    folds = cv_splitter()
    scorers = build_scorers(config.PRECISION_FLOOR)
    rows, fold_rows = [], []
    for name, pipe in [("Dummy (stratified)", build_dummy()),
                       ("Logistic Regression benchmark", build_lr_benchmark())]:
        out = with_retry(lambda n: cross_validate(pipe, X_fit, y_train, cv=folds, scoring=scorers, n_jobs=n),
                         name)
        rows.append(summarise(name, out))
        for k in range(config.N_FOLDS):
            fold_rows.append({"model": name, "fold": k + 1,
                              **{m: float(out[f"test_{m}"][k]) for m in METRIC_NAMES}})
    baseline = pd.DataFrame(rows)
    baseline.to_csv(config.TABLES_DIR / "baseline_cv.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(config.BASELINE_FOLDS_PATH, index=False)
    print(baseline.round(3).T)

    # 3. Check the precision floor on out-of-fold LR predictions -----------
    oof = with_retry(lambda n: cross_val_predict(build_lr_benchmark(), X_fit, y_train, cv=folds,
                                                 method="predict_proba", n_jobs=n)[:, 1], "LR out-of-fold")
    floors = [0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
    check = pd.DataFrame({
        "precision_floor": floors,
        "recall_at_floor": [recall_at_precision_floor(y_train, oof, f) for f in floors],
        "customers_flagged_per_100": [
            100 * (oof >= threshold_at_precision_floor(y_train, oof, f)).mean() for f in floors
        ],
    })
    check.to_csv(config.TABLES_DIR / "precision_floor_check.csv", index=False)
    release_workers()  # free memory before plotting
    print(check.round(3))

    floor = config.PRECISION_FLOOR
    lr_recall = recall_at_precision_floor(y_train, oof, floor)
    # The floor is useful only if it is reachable and leaves room to improve.
    if not 0.05 < lr_recall < 0.95:
        raise SystemExit(f"The {floor:.0%} floor gives recall {lr_recall:.1%}: unreachable or trivial; "
                         "revisit the assumption before going on")

    lr = baseline.set_index("model").loc["Logistic Regression benchmark"]
    # v2: a fixed 2-point margin. v1 used max(0.02, fold SD); the fold SD (0.094) was so
    # large that almost every variant counted as a tie (decision log #23).
    margin = config.MIN_IMPROVEMENT_MARGIN
    frozen = {
        "frozen_at": datetime.now().isoformat(timespec="seconds"),
        "precision_floor": floor,
        "min_improvement_margin": round(margin, 4),
        "margin_rule": "fixed 0.02 (2 percentage points of recall at the floor)",
        "lr_benchmark_recall_at_floor_cv_mean": round(float(lr["recall_at_floor_mean"]), 4),
        "lr_benchmark_recall_at_floor_cv_std": round(float(lr["recall_at_floor_std"]), 4),
        "lr_benchmark_recall_at_floor_oof": round(lr_recall, 4),
        "success_threshold_recall_at_floor": round(float(lr["recall_at_floor_mean"]) + margin, 4),
        "roc_auc_target": round(float(lr["roc_auc_mean"]), 3),
        "pr_auc_target": round(float(lr["pr_auc_mean"]), 3),
        "target_rule": "final model must at least match the LR benchmark's CV ROC-AUC and PR-AUC",
        "selection_rule": (
            "Keep the variants whose CV mean ROC-AUC and PR-AUC reach the targets. Rank them "
            "by CV mean recall at the floor; among those within the margin of the top score, "
            f"choose the most interpretable (order: {', '.join(config.INTERPRETABILITY_ORDER)}). "
            "If no variant reaches both targets, apply the same rule to all variants and "
            "report that the targets were missed."
        ),
        "n_features": len(config.FEATURES),
        "features": config.FEATURES,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
    }
    with open(config.FROZEN_CRITERIA_PATH, "w", encoding="utf-8") as f:
        json.dump(frozen, f, indent=2)
    print("FROZEN:", json.dumps(frozen, indent=2))

    # Figure: where the floor sits on the benchmark's PR curve ---------------
    precision, recall, _ = precision_recall_curve(y_train, oof)
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.plot(recall, precision, color=plots.MODEL_COLORS["Logistic Regression"],
            label="Logistic Regression benchmark (out-of-fold)")
    ax.axhline(floor, color=plots.INK_2, linewidth=1)
    ax.axhline(y_train.mean(), color=plots.NEUTRAL, linewidth=1)
    ax.text(0.99, floor + 0.015, f"Precision floor {floor:.0%}", ha="right", color=plots.INK_2)
    ax.text(0.99, y_train.mean() + 0.015, f"Random guessing ({y_train.mean():.1%})",
            ha="right", color=plots.INK_2)
    ax.plot([lr_recall], [floor], marker="o", markersize=9, color=plots.MODEL_COLORS["Logistic Regression"],
            markeredgecolor="white", markeredgewidth=2)
    ax.annotate(f"Recall {lr_recall:.1%} at the floor", (lr_recall, floor),
                xytext=(lr_recall + 0.06, floor + 0.12), color=plots.INK,
                arrowprops=dict(arrowstyle="-", color=plots.INK_2, linewidth=1))
    ax.set_xlabel("Recall (share of churners caught)")
    ax.set_ylabel("Precision (share of flagged who churn)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Setting the precision floor on the benchmark")
    plots.save(fig, "baseline_pr_curve")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--refreeze", action="store_true",
                        help="overwrite previously frozen criteria (resets the experiment)")
    main(parser.parse_args().refreeze)
