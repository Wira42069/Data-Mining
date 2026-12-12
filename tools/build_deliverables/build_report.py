"""Assemble the final report (DOCX) from the pipeline outputs. Usage: python build_report.py <project_root>"""
import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from docx_helpers import Report
from report_ch123 import chapter1, chapter2, chapter3, cover, front_matter
from report_ch45 import chapter4, chapter5, executive_summary
from report_ch6 import chapter6, references

ROOT = Path(sys.argv[1])
REPORTS = ROOT / "reports"
TABLES = REPORTS / "tables"
FIGS = REPORTS / "figures"
ASSETS = ROOT / "deliverables" / "assets"
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402  (plain settings module; no heavy imports)

# Wall-clock time of a full single-core run on the project laptop (stages 00-07), measured in v2.
RUNTIME_TEXT = "3.5 hours"


def _maybe_csv(name):
    path = TABLES / name
    return pd.read_csv(path) if path.exists() else None


def _count_tests():
    """Number of collected pytest tests (falls back to counting test functions)."""
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    try:
        out = subprocess.run([str(py if py.exists() else sys.executable), "-m", "pytest", "--collect-only"],
                             cwd=ROOT, capture_output=True, text=True, timeout=600).stdout
        m = re.search(r"(\d+) tests? collected", out)
        if m:
            return int(m.group(1))
        per_file = re.findall(r"^\S+\.py: (\d+)$", out, flags=re.M)  # pytest -qq output
        if per_file:
            return sum(int(n) for n in per_file)
    except (OSError, subprocess.SubprocessError):
        pass
    return sum(f.read_text(encoding="utf-8").count("def test_") for f in (ROOT / "tests").glob("test_*.py"))


def _numeric_ranges():
    summary = pd.read_csv(TABLES / "numeric_summary.csv", index_col=[0, 1])
    return {f: (float(summary.loc[(f, "min")].min()), float(summary.loc[(f, "max")].max()))
            for f in config.NUMERIC_FEATURES}


def _n_encoded(features, churn_by_cat):
    counts = churn_by_cat.groupby("feature")["category"].nunique()
    return sum(1 if f not in counts.index else (1 if counts[f] == 2 else int(counts[f])) for f in features)


def load_ctx():
    q = json.loads((TABLES / "data_quality.json").read_text(encoding="utf-8"))
    fz = json.loads((REPORTS / "frozen_criteria.json").read_text(encoding="utf-8"))
    tr = json.loads((REPORTS / "test_results.json").read_text(encoding="utf-8"))
    ctx = {
        "rows": q["rows"], "cols": q["columns"], "churned": q["churned"], "stayed": q["stayed"],
        "churn_rate": q["churn_rate"], "blank_total": q["blank_total_charges"],
        "dup_rows": q["duplicate_rows_on_predictors"], "corr_tt": q["corr_tenure_total_charges"],
        "n_features": q["predictors_used"], "n_numeric": q["numeric_predictors"],
        "n_categorical": q["categorical_predictors"], "n_attributes": q["attributes_kept"],
        "floor": fz["precision_floor"], "margin": fz["min_improvement_margin"],
        "lr_cv": fz["lr_benchmark_recall_at_floor_cv_mean"], "lr_cv_std": fz["lr_benchmark_recall_at_floor_cv_std"],
        "lr_oof": fz["lr_benchmark_recall_at_floor_oof"],
        "success_threshold": fz["success_threshold_recall_at_floor"],
        "roc_target": fz["roc_auc_target"], "pr_target": fz["pr_auc_target"],
        "train_n": fz["train_size"], "test_n": fz["test_size"],
        "seed": config.RANDOM_STATE, "folds": config.N_FOLDS, "n_boot": config.N_BOOTSTRAP,
        "spw": (1 - fz["train_churn_rate"]) / fz["train_churn_rate"],
        "n_iter": config.N_ITER_BY_MODEL, "runtime_text": RUNTIME_TEXT,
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
        "robust_feat": _maybe_csv("robust_feature_checks.csv"),
        "robust_folds": _maybe_csv("robust_nested_folds.csv"),
        "baseline_folds": pd.read_csv(TABLES / "baseline_folds.csv"),
        "tiers": pd.read_csv(TABLES / "test_risk_tiers.csv"),
        "errors": pd.read_csv(TABLES / "test_error_analysis.csv"),
        "coefs": pd.read_csv(TABLES / "model_coefficients.csv"),
        "subgroup_tests": pd.read_csv(TABLES / "test_subgroup_tests.csv"),
        "numeric_ranges": _numeric_ranges(),
        "n_tests": _count_tests(),
        "figs": FIGS, "assets": ASSETS,
        "whatif": (json.loads((Path(__file__).with_name("whatif.json")).read_text())
                   if Path(__file__).with_name("whatif.json").exists() else None),
    }
    ctx["n_encoded"] = _n_encoded(fz["features"], ctx["churn_by_cat"])
    variants = {m: sum(1 for s in ("none", "smote", "class_weight") if not (m == "KNN" and s == "class_weight"))
                for m in config.N_ITER_BY_MODEL}
    ctx["n_fits"] = sum(variants[m] * n * config.N_FOLDS for m, n in config.N_ITER_BY_MODEL.items())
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
    references(R, ctx)
    chapter6(R, ctx)
    out = ROOT / "deliverables" / "Final_Report_Churn_Prediction.docx"
    R.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
