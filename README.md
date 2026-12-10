# Telecom Customer Churn Classification for Retention Support

COMP6140001 Data Mining – Final Project (BINUS University, 2026/2027)

We build and compare classification models that flag telecom customers who are likely to
churn, using the IBM Telco Customer Churn sample dataset, and follow the full
**Knowledge Discovery in Databases (KDD)** process: selection, preprocessing,
transformation, data mining and interpretation/evaluation. The final model is explained
with SHAP and served in a Streamlit demo for a retention team.

**Live demo:** <https://data-mining-5nwk32brrcqkszgktqe3ww.streamlit.app/>
(free Streamlit Community Cloud; the first visit after a quiet period takes about a minute to wake up).

<!-- RESULTS -->
## Results at a glance

| | |
|---|---|
| Selected model | **Logistic Regression + Original data** (frozen selection rule) |
| Best cross-validated variant | Logistic Regression + Original data – recall at 70% precision 0.528 |
| Test recall at 70% precision | 0.452 (95% CI 0.307–0.588) |
| Test precision / recall at the frozen threshold | 0.669 / 0.503 (188 of 281 flagged customers churned) |
| Test ROC-AUC / PR-AUC | 0.848 / 0.641 |
| Calling the riskiest 20% | reaches 51% of all churners (2.5× random) |
| Strongest drivers (SHAP, attribute groups) | Tenure & total charges, Services & monthly charges, Contract, Partner & dependents |

No variant beat plain Logistic Regression by more than the frozen margin (0.094): the best, Logistic Regression + Original data, gained +0.005. The top variant is itself a tuned Logistic Regression, so it was selected. Test figures come from a single evaluation of 1,409 held-out customers
(374 churners) with 1,000-sample bootstrap confidence intervals. Full discussion:
`deliverables/Final_Report_Churn_Prediction.pdf`.
<!-- /RESULTS -->

## Quick start

Requirements: Python 3.10+ and about 2 GB of free memory.

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_all.py          # all stages, about 1.5-2.5 hours (stages 03 and 07 are slow)
streamlit run app/streamlit_app.py # demo at http://localhost:8501
python -m pytest                   # automated tests, under a minute
```

`run_all.py` downloads the dataset from Kaggle if `data/raw/Telco_customer_churn.xlsx`
is missing. If the download is blocked, get the file by hand from
<https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset> (see `data/README.md`).

Each stage can also be run on its own, e.g. `python scripts/04_select_and_test.py`.
Stages 03 and 07 cache every finished unit of work in `models/cv_cache/` and
`models/robustness_cache/`, so an interrupted run resumes where it stopped (`--fresh` re-runs
everything). On a machine with more free memory, set `CHURN_N_JOBS=8` (default 3) to use more
CPU cores; with little memory, `CHURN_N_JOBS=1`.

## Pipeline

| Stage | Script | KDD stage | Input | Output |
|---|---|---|---|---|
| 00 | `scripts/00_download_data.py` | Selection | Kaggle link | `data/raw/Telco_customer_churn.xlsx` |
| 01 | `scripts/01_explore_data.py` | Selection / Preprocessing | raw file | data-quality report, EDA figures |
| 02 | `scripts/02_baseline_and_freeze.py` | Evaluation design | raw file | train/test split, baselines, **frozen criteria** |
| 03 | `scripts/03_compare_models.py` | Transformation / Data mining | training set | CV comparison of 17 variants, best settings |
| 04 | `scripts/04_select_and_test.py` | Evaluation | CV results, test set | calibrated final model, single test evaluation |
| 05 | `scripts/05_explain_model.py` | Interpretation | final model | SHAP per attribute group: importance, per-segment direction, two hypothetical profiles; `models/shap_background.npz` so the demo can explain scores without the raw data |
| 06 | `scripts/06_sensitive_feature_check.py` | Evaluation | final settings | Gender / Senior Citizen check |
| 07 | `scripts/07_robustness_checks.py` | Evaluation (robustness) | training set only | nested CV, larger search budget, Logistic Regression variants; does not change the final model |
| — | `app/streamlit_app.py` | Interpretation (use) | final model | interactive demo |

Key design choices:

* **No leakage.** Churn Value, Churn Score, CLTV and Churn Reason are dropped (they encode the
  outcome). Encoding, scaling and SMOTENC live inside one pipeline that is refitted on every
  training fold. The test set is used once, for the final model only.
* **Business metric.** Models are ranked by *recall at a 70% precision floor*: work down the
  risk-ranked list while at least 7 in 10 flagged customers really churn, and catch as many
  churners as possible.
* **Frozen criteria.** The floor, the minimum improvement margin, the AUC targets and the
  selection rule were written to `reports/frozen_criteria.json` after the baseline run and
  before any other model was tuned.
* **17 variants.** Logistic Regression, Decision Tree, Random Forest, SVM, KNN and XGBoost ×
  {original data, SMOTENC, class weights} (KNN has no class weights), tuned with random search
  on the same five stratified folds.
* **Calibrated output.** The final model's scores are Platt-calibrated on out-of-fold
  predictions; the High-risk threshold is where out-of-fold precision reaches 70%.
* **Robustness without re-using the test set.** Stage 07 re-checks the model choice with nested
  cross-validation, a three-times larger search for Random Forest and XGBoost, and Logistic
  Regression without each of the collinear charge columns. It only uses training data and is
  reported as a check; the final model and its single test result stay as they are.

## Repository layout

```
src/                    reusable modules
  config.py             paths, column lists, seeds, evaluation settings
  data.py               load, clean, select, split (KDD 1-2)
  features.py           one-hot encoding + scaling (KDD 3)
  models.py             model zoo, imbalance strategies, search spaces (KDD 4)
  metrics.py            recall at precision floor, scorers, bootstrap CIs
  final_model.py        calibrated ChurnRiskModel used by the demo
  explain.py            SHAP wrapper: sums one-hot columns per attribute and per attribute group (KDD 5)
  profiles.py           two hypothetical customers for examples
  scoring.py            demo logic: read/validate customer files, score, actions, call value
  plots.py, utils.py    chart style, helpers
scripts/                numbered pipeline stages + run_all.py
tests/                  automated tests (pytest)
app/streamlit_app.py    demo application
app/requirements.txt    lighter package list used by Streamlit Community Cloud
app/sample_customers.csv  eight hypothetical customers for the batch-scoring tab
notebooks/              KDD_walkthrough.ipynb - guided tour of the outputs
reports/figures, tables every figure and table used in the report
reports/*.json          frozen criteria and test results
models/                 split indices, best hyperparameters, final model
docs/                   decision log, demo video script
tools/build_deliverables/  rebuilds the report, slides and screenshots from the outputs
deliverables/           final report (DOCX/PDF), slides, screenshots
```

## Inputs and outputs

* **Input:** `data/raw/Telco_customer_churn.xlsx` (7,043 customers × 33 columns).
* **Model input:** 19 attributes – 3 numeric (Tenure Months, Monthly Charges, Total Charges) and
  16 categorical (demographics, services, contract and billing).
* **Model output:** calibrated churn probability, risk label (High / Medium / Low) and the
  attributes that raise or lower the risk.

## Demo app

Three tabs: score one customer (with the reasons and suggested retention actions), score an
uploaded CSV/Excel list, and the model's test results. The list upload checks every column and
value against what the model saw in training and names the rows to fix. Below a scored list, a
**retention value estimate** compares calling the High-risk customers, High + Medium, everyone, or
only customers with a positive expected value. It uses the calibrated probabilities with three
assumptions the user sets (cost per call, share of churners the offer keeps, extra months kept);
those assumptions are not results of this project.

Streamlit Community Cloud installs `app/requirements.txt` (the packages the app needs to run,
without the training-only ones) and reads the trained model from `models/`.

## Tests

`python -m pytest` runs 44 checks in under a minute: data cleaning and the leakage guard, the
saved split, the recall-at-precision-floor metric (including when the floor cannot be reached),
the one-hot column bookkeeping behind the SHAP groups, SHAP additivity (base value + group
contributions = model score), the saved model's risk bands, and the demo's file reading,
validation and value calculations. Tests that need the dataset or the trained model are skipped
if those files are missing.

## Data and licence

The IBM Telco Customer Churn data describes a **fictional** company. Neither IBM nor Kaggle
states a licence that clearly allows redistribution, so the file is not included here; the
download script fetches it from the public Kaggle page. No individual customer rows are shown in
this repository or the report.

## AI assistance

An AI assistant (Claude, Anthropic) was used for code, experiments and document drafts, working
from the group's proposal. How it was used, and what the group checked, is set out in the AI Use
Declaration in the report appendix. That declaration is still a **draft** for the group to
review and complete before submission.
