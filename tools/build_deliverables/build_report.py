"""Assemble the final report (DOCX) from the pipeline outputs. Usage: python build_report.py <project_root>"""
import json
import sys
from pathlib import Path

import pandas as pd

from docx_helpers import Report
from report_ch123 import chapter1, chapter2, chapter3, cover, front_matter
from report_ch45 import chapter4, chapter5, executive_summary
from report_ch6 import chapter6

ROOT = Path(sys.argv[1])
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGS = REPORTS / "figures"
ASSETS = ROOT / "deliverables" / "assets"


def _maybe_csv(name):
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


def load_ctx():
    q = json.loads((TABLES / "data_quality.json").read_text())
    fz = json.loads((REPORTS / "frozen_criteria.json").read_text())
    tr = json.loads((REPORTS / "test_results.json").read_text())
    ctx = {
        "rows": q["rows"], "cols": q["columns"], "churned": q["churned"], "stayed": q["stayed"],
        "churn_rate": q["churn_rate"], "blank_total": q["blank_total_charges"],
        "dup_rows": q["duplicate_rows_on_predictors"], "corr_tt": q["corr_tenure_total_charges"],
        "n_features": q["predictors_used"], "n_numeric": q["numeric_predictors"],
        "n_categorical": q["categorical_predictors"], "n_encoded": 40,
        "floor": fz["precision_floor"], "margin": fz["min_improvement_margin"],
        "lr_cv": fz["lr_benchmark_recall_at_floor_cv_mean"], "lr_cv_std": fz["lr_benchmark_recall_at_floor_cv_std"],
        "lr_oof": fz["lr_benchmark_recall_at_floor_oof"],
        "success_threshold": fz["success_threshold_recall_at_floor"],
        "roc_target": fz["roc_auc_target"], "pr_target": fz["pr_auc_target"],
        "train_n": fz["train_size"], "test_n": fz["test_size"],
        "seed": 42, "folds": 5, "n_boot": 1000, "spw": 2.77,
        "frozen": fz, "test": tr,
        "cv": pd.read_csv(TABLES / "cv_model_comparison.csv"),
        "folds_df": pd.read_csv(TABLES / "cv_fold_scores.csv"),
        "baseline": pd.read_csv(TABLES / "baseline_cv.csv"),
        "floor_check": pd.read_csv(TABLES / "precision_floor_check.csv"),
        "gains": pd.read_csv(TABLES / "test_gains.csv"),
        "subgroups": pd.read_csv(TABLES / "test_subgroups.csv"),
        "ablation": pd.read_csv(TABLES / "sensitive_ablation_cv.csv"),
        "shap_imp": pd.read_csv(TABLES / "shap_group_importance.csv"),
        "shap_feat": pd.read_csv(TABLES / "shap_feature_importance.csv"),
        "shap_seg": pd.read_csv(TABLES / "shap_by_segment.csv"),
        "shap_coll": json.loads((TABLES / "shap_collinearity.json").read_text()),
        "shap_profiles": pd.read_csv(TABLES / "shap_example_profiles.csv"),
        "churn_by_cat": pd.read_csv(TABLES / "churn_rate_by_category.csv"),
        "tenure_bands": pd.read_csv(TABLES / "churn_by_tenure_band.csv"),
        "selection": pd.read_csv(TABLES / "selection.csv"),
        "paired": pd.read_csv(TABLES / "paired_fold_comparison.csv"),
        "best_params": json.loads((ROOT / "models" / "best_params.json").read_text()),
        "robust": (json.loads((REPORTS / "robustness_results.json").read_text())
                   if (REPORTS / "robustness_results.json").exists() else None),
        "robust_nested": _maybe_csv("robust_nested_cv.csv"),
        "robust_proc": _maybe_csv("robust_nested_procedure.csv"),
        "robust_budget": _maybe_csv("robust_search_budget.csv"),
        "robust_lr": _maybe_csv("robust_lr_variants.csv"),
        "figs": FIGS, "assets": ASSETS,
        "whatif": (json.loads((Path(__file__).with_name("whatif.json")).read_text())
                   if Path(__file__).with_name("whatif.json").exists() else None),
    }
    family = tr["selected_variant"].split(" | ")[0]
    ctx["shap_unit"] = {"Logistic Regression": "log-odds", "XGBoost": "log-odds",
                        "SVM": "SVM margin"}.get(family, "probability")
    ctx["executive_summary"] = executive_summary(ctx)
    return ctx


def main():
    ctx = load_ctx()
    R = Report()
    cover(R, ctx)
    front_matter(R, ctx)
    chapter1(R, ctx)
    chapter2(R, ctx)
    chapter3(R, ctx, ROOT, ASSETS)
    chapter4(R, ctx)
    chapter5(R, ctx)
    chapter6(R, ctx)
    out = ROOT / "deliverables" / "Final_Report_Churn_Prediction.docx"
    R.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
