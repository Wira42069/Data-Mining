"""Create notebooks/KDD_walkthrough.ipynb (a guided tour of the pipeline outputs)."""
import json
import sys
from pathlib import Path

import nbformat as nbf

out = Path(sys.argv[1])
_rb_path = out.resolve().parent.parent / "reports" / "robustness_results.json"
_rb = json.loads(_rb_path.read_text(encoding="utf-8")) if _rb_path.exists() else None
ROBUST_BULLET = "" if not _rb or _rb["nested_best_other_minus_lr"] <= _rb["margin"] else (
    "\n" f"* Nested CV puts {_rb['nested_best_other_model']} {_rb['nested_best_other_minus_lr'] * 100:.1f} points ahead of "
    "Logistic Regression, within the spread between folds: the simple model is a defensible choice, not a clear winner.")
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Telecom Customer Churn – KDD Walkthrough

This notebook walks through the five KDD stages of the project and shows the results produced by the
pipeline scripts in `scripts/`. It **reads** the saved outputs, so it runs in seconds.

To regenerate every output from scratch first run (from the project root; about 3.5 hours on one core):

```bash
python scripts/run_all.py
```

| KDD stage | Script | What this notebook shows |
|---|---|---|
| 1 Selection | `01_explore_data.py` | dataset size, column groups, class balance |
| 2 Preprocessing | `src/data.py` | data-quality fixes, train/test split |
| 3 Transformation | `src/features.py` | one-hot encoding + scaling inside the pipeline |
| 4 Data Mining | `03_compare_models.py` | 17 tuned variants compared with 5-fold CV |
| 5 Interpretation / Evaluation | `04_…` to `07_…` | test evaluation, SHAP, fairness and robustness checks |

No individual customer rows are displayed (the dataset is linked, not re-hosted).
""")
code("""
import json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm notice; it would print local paths
import pandas as pd
from IPython.display import Image, display

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
from src import config
from src.data import load_raw, clean, load_dataset, load_split
pd.set_option("display.max_columns", 30)
FIG = config.FIGURES_DIR
""")
md("## 1. Selection – what is in the file?")
code("""
raw = load_raw()
print(f"{raw.shape[0]:,} rows x {raw.shape[1]} columns")
pd.read_csv(config.TABLES_DIR / "data_overview.csv")
""")
code("""
print("Predictors used by the model:", len(config.FEATURES))
print("Kept for EDA and checks only:", config.EXCLUDED_FEATURES)
print("Dropped (leakage):", config.LEAKAGE_COLUMNS)
print("Dropped (ID / location):", config.ID_LOCATION_COLUMNS)
display(Image(FIG / "eda_class_balance.png", width=520))
""")
md("## 2. Preprocessing – data quality and the train/test split")
code("""
quality = json.loads((config.TABLES_DIR / "data_quality.json").read_text(encoding="utf-8"))
quality
""")
code("""
X_train, X_test, y_train, y_test = load_split()
print(f"Train: {len(X_train):,} customers, churn rate {y_train.mean():.1%}")
print(f"Test : {len(X_test):,} customers, churn rate {y_test.mean():.1%}")
print("Blank Total Charges after cleaning:", int(X_train['Total Charges'].isna().sum() + X_test['Total Charges'].isna().sum()))
""")
code("""
display(Image(FIG / "eda_churn_rate_by_category.png", width=820))
display(Image(FIG / "eda_churn_by_tenure_band.png", width=520))
""")
md("""
## 3. Transformation – encoding and scaling inside the pipeline

The preprocessor is fitted on training rows only. Inside cross-validation it is refitted on every training fold,
so validation rows never influence the encoding, the scaling or SMOTE-NC.
""")
code("""
from src.features import build_preprocessor, output_feature_names
prep = build_preprocessor().fit(X_train)
names = output_feature_names(prep)
print(len(names), "encoded columns, e.g.", names[:8])
""")
md("## 4. Data Mining – frozen criteria and the model comparison")
code("""
frozen = json.loads(config.FROZEN_CRITERIA_PATH.read_text(encoding="utf-8"))
{k: frozen[k] for k in ["precision_floor", "min_improvement_margin", "lr_benchmark_recall_at_floor_cv_mean",
                        "success_threshold_recall_at_floor", "roc_auc_target", "pr_auc_target"]}
""")
code("""
cv = pd.read_csv(config.CV_RESULTS_PATH)
cols = ["variant", "recall_at_floor_mean", "recall_at_floor_std", "pr_auc_mean", "roc_auc_mean",
        "precision_mean", "recall_mean", "f1_mean"]
cv[cols].round(3)
""")
code("""
display(Image(FIG / "cv_recall_at_floor.png", width=700))
display(Image(FIG / "cv_pr_curves.png", width=600))
""")
md("## 5. Evaluation and interpretation")
code("""
res = json.loads(config.TEST_RESULTS_PATH.read_text(encoding="utf-8"))
print("Selected:", res["selected_variant"], "-", res["selection_reason"])
test = pd.DataFrame({"value": res["test"]}).T
test
""")
code("""
pd.DataFrame(res["test_ci95"], index=["CI 2.5%", "CI 97.5%"]).round(3)
""")
code("""
display(Image(FIG / "test_confusion_matrix.png", width=420))
display(Image(FIG / "test_cumulative_gains.png", width=560))
pd.read_csv(config.TABLES_DIR / "test_gains.csv").round(3)
""")
code("""
# SHAP is summed per attribute group: Total Charges grows with tenure, so the two are read together.
# Monthly Charges is left out of the model because it is almost the sum of the service prices.
print(json.loads((config.TABLES_DIR / "shap_collinearity.json").read_text(encoding="utf-8")))
display(Image(FIG / "shap_importance.png", width=600))
pd.read_csv(config.TABLES_DIR / "shap_group_importance.csv").round(4)
""")
code("""
display(Image(FIG / "shap_by_segment.png", width=650))
pd.read_csv(config.TABLES_DIR / "shap_by_segment.csv").round(3)
""")
md("### Scoring two hypothetical customers with the saved model")
code("""
import joblib
from src.explain import ChurnExplainer
model = joblib.load(config.FINAL_MODEL_PATH)
explainer = ChurnExplainer(model, X_train)

from src.profiles import profiles_frame
profiles = profiles_frame()   # two hypothetical customers
for name, row in profiles.iterrows():
    p = model.predict_proba(row.to_frame().T)[0]
    print(f"{name}: churn probability {p:.1%} -> {model.risk_label(p)} risk")
    display(explainer.explain_one(row.to_frame().T, top_k=5).round(3))
""")
md("""
## 6. Fairness check (stage 06)

The model does not use Gender or Senior Citizen, but it could still treat these groups differently through
related attributes. Precision and recall per group on the test set, two-proportion z-tests, and a
cross-validated check of what adding the attributes back would change.
""")
code("""
display(pd.read_csv(config.TABLES_DIR / "test_subgroups.csv").round(3))
display(pd.read_csv(config.TABLES_DIR / "test_subgroup_tests.csv").round(3))
pd.read_csv(config.TABLES_DIR / "sensitive_ablation_cv.csv").round(3)
""")
md("""
## 7. Robustness checks (stage 07, training data only)

These use only the training set and do not change the final model. Nested CV shows how optimistic the
stage 03 scores are and audits the whole selection procedure; a larger search checks whether the
strongest flexible models were held back by the search budget; the feature checks add Monthly Charges
back or remove Total Charges.
""")
code("""
rob = config.REPORTS_DIR / "robustness_results.json"
if rob.exists():
    print(json.dumps(json.loads(rob.read_text(encoding="utf-8")), indent=2))
    display(Image(FIG / "robust_nested_vs_flat.png", width=650))
    for name in ["robust_nested_cv", "robust_nested_procedure", "robust_search_budget", "robust_feature_checks"]:
        table = pd.read_csv(config.TABLES_DIR / f"{name}.csv")
        display(table.drop(columns=[c for c in ["params"] if c in table]).round(3))
else:
    print("Run scripts/07_robustness_checks.py first.")
""")
md("""
## Summary

* Leakage columns, identifiers and location fields were removed. The model uses 16 attributes: the monthly
  bill (the sum of the service prices), Gender and Senior Citizen are kept only for EDA and the checks.
* All preprocessing and resampling happen inside the pipeline, so cross-validation scores are leak-free.
* 17 model variants were tuned on the same five folds and compared on recall at a 70% precision floor.
* The final model was selected with a rule frozen before tuning, calibrated, and evaluated on the test set.
* The fairness check (stage 06) and nested CV, a larger search and feature checks (stage 07) test that choice.""" +
   ROBUST_BULLET + """
* See the final report for the full discussion.
""")
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, out)
print("wrote", out)
