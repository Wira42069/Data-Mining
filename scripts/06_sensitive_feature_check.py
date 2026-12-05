"""
Stage 6 - Sensitivity check for the demographic attributes Gender and Senior Citizen.

The proposal (section 3, data quality) asks whether these attributes should be
kept and whether performance differs across these groups. Two checks:

  1. Ablation (training set, cross-validation only): re-run the selected
     variant with the same settings and folds, without Gender, without Senior
     Citizen, and without both. Compare the main metric.
  2. Subgroup results on the test set come from stage 04
     (reports/tables/test_subgroups.csv) and are summarised here.

This stage informs recommendations; it does NOT change the final model, which
was fixed before the test set was used.

Input : stage 03/04 outputs
Output: reports/tables/sensitive_ablation_cv.csv
"""
import json

import pandas as pd
from sklearn.model_selection import cross_validate

import _bootstrap  # noqa: F401
from src import config
from src.data import cv_splitter, load_split
from src.metrics import build_scorers
from src.models import build_pipeline
from src.utils import release_workers


def main() -> None:
    with open(config.TEST_RESULTS_PATH) as f:
        results = json.load(f)
    with open(config.BEST_PARAMS_PATH) as f:
        spec = json.load(f)[results["selected_variant"]]
    with open(config.FROZEN_CRITERIA_PATH) as f:
        floor = json.load(f)["precision_floor"]

    X_train, _, y_train, _ = load_split()
    spw = float((y_train == 0).sum() / (y_train == 1).sum())
    scorers = {k: v for k, v in build_scorers(floor).items() if k in ("recall_at_floor", "pr_auc", "roc_auc")}

    settings = {
        "All 19 attributes (final model)": [],
        "Without Gender": ["Gender"],
        "Without Senior Citizen": ["Senior Citizen"],
        "Without Gender and Senior Citizen": ["Gender", "Senior Citizen"],
    }
    rows = []
    for label, removed in settings.items():
        categorical = [c for c in config.CATEGORICAL_FEATURES if c not in removed]
        pipe = build_pipeline(spec["model"], spec["strategy"], spw, categorical=categorical)
        pipe.set_params(**{f"clf__{k}": v for k, v in spec["params"].items()})
        cols = config.NUMERIC_FEATURES + categorical
        out = cross_validate(pipe, X_train[cols], y_train, cv=cv_splitter(), scoring=scorers,
                             n_jobs=config.N_JOBS)
        row = {"setting": label}
        for m in scorers:
            row[f"{m}_mean"] = out[f"test_{m}"].mean()
            row[f"{m}_std"] = out[f"test_{m}"].std(ddof=1)
        rows.append(row)
        print(f"{label:<36} recall@floor {row['recall_at_floor_mean']:.3f} | "
              f"PR-AUC {row['pr_auc_mean']:.3f} | ROC-AUC {row['roc_auc_mean']:.3f}")
    release_workers()
    table = pd.DataFrame(rows)
    table.to_csv(config.TABLES_DIR / "sensitive_ablation_cv.csv", index=False)

    sub = pd.read_csv(config.TABLES_DIR / "test_subgroups.csv")
    print("\nTest-set subgroup results (from stage 04):")
    print(sub.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
