# Decision log

A record of modelling decisions, in the order they were made, so the report and the
AI Use Declaration can be written from facts. Values come from the files named in
each entry. Fill in the owner column for each decision.

| # | Date (2026) | Stage | Decision | Reason | Evidence / file | Owner |
|---|---|---|---|---|---|---|
| 1 | Oct 12 | Selection | Use IBM Telco Customer Churn (Kaggle copy, `Telco_customer_churn.xlsx`) | Public, documented, realistic churn problem with 26.5% churn | `data/README.md` | |
| 2 | Oct 12 | Selection | Link to Kaggle, do not re-host the file | Neither IBM nor Kaggle clearly grants redistribution rights | `data/README.md` | |
| 3 | Proposal | Selection | Drop Churn Value, Churn Score, CLTV, Churn Reason | Target leakage: derived from or only exist because of the outcome | `src/config.py` (`LEAKAGE_COLUMNS`) | |
| 4 | Proposal | Selection | Drop CustomerID, Count and all location fields | Identify a row or a place; Country/State are constant | `src/config.py` (`ID_LOCATION_COLUMNS`) | |
| 5 | Dec 4 | Preprocessing | Set the 11 blank Total Charges to 0 | All 11 have tenure 0 (not billed yet); fixed per-row rule, safe before the split | `reports/tables/data_quality.json` | |
| 6 | Dec 4 | Preprocessing | Keep 40 rows that share identical predictor values | No duplicate IDs; identical simple plans are plausible | `reports/tables/data_quality.json` | |
| 7 | Proposal | Validation | Stratified 80/20 split, seed 42; test set used once | Keeps the 26.5% churn rate in both parts; honest final estimate | `models/train_test_split.json` | |
| 8 | Proposal | Transformation | One-hot + standardisation + SMOTENC inside one pipeline, refitted per fold | Prevents train–test contamination | `src/features.py`, `src/models.py` | |
| 9 | Proposal | Data mining | 6 models x 3 imbalance strategies (KNN has no class weights) = 17 variants | Diverse model families; compare imbalance handling fairly | `src/models.py` | |
| 10 | Dec 4 | Evaluation | **Froze** precision floor 70%, margin 0.094, ROC-AUC target 0.859, PR-AUC target 0.680, selection rule | Set from the baseline run only, before any other model was tuned | `reports/frozen_criteria.json` | |
| 11 | Dec 4 | Data mining | Random search, 20 candidates per variant, refit on recall at the floor | Efficient search with the frozen main metric | `scripts/03_compare_models.py` | |
| 12 | Dec 5 | Evaluation | Final model: **Logistic Regression + Original data** (C = 73.9, L1 penalty), the top CV variant (recall at the floor 0.528 ± 0.095) | It is both the best variant and the most interpretable; its gain over the untuned LR benchmark (+0.005) is far below the frozen margin, so no complex model clearly won | `reports/tables/selection.csv`, `reports/test_results.json` | |
| 13 | Dec 4 | Evaluation | Platt calibration on out-of-fold scores; High-risk threshold where OOF precision = 70% | Realistic probabilities for the demo; threshold fixed before testing | `src/final_model.py` | |
| 14 | Dec 4 | Interpretation | Show SHAP local explanations for two hypothetical customers only | No row-level data in the report or repository | `src/profiles.py` | |
| 15 | Dec 4 | Evaluation | Keep Gender and Senior Citizen in the frozen model; report subgroup results and an ablation | The proposal asked to check, not to drop in advance | `reports/tables/test_subgroups.csv`, `sensitive_ablation_cv.csv` | |
| 16 | Dec 4 | Data mining | Cache every tuned variant and retry in one process if a worker crashes | A low-memory crash (Windows access violation in libsvm) lost a 20-minute run; the cache makes the stage resumable | `scripts/03_compare_models.py`, `models/cv_cache/` | |
| 17 | Dec 4 | Evaluation | Add a paired fold-by-fold comparison with the LR benchmark as supporting evidence only | The frozen margin (0.094) is large because the metric is noisy per fold; paired differences remove shared fold noise. Added after the baseline freeze and before the test set was used; it does not change the frozen rule | `reports/tables/paired_fold_comparison.csv` | |
| 18 | Dec 5 | Interpretation | Report SHAP per attribute group (8 groups, `config.FEATURE_GROUPS`) instead of per attribute; show direction as mean group SHAP per customer segment | Monthly Charges is almost the sum of the service prices (R² = 0.9988) and tenure correlates with Total Charges (r = 0.83), so per-attribute SHAP values offset each other (Monthly Charges alone looked strongest). Group sums are exact because SHAP is additive. The model itself is unchanged | `reports/tables/shap_group_importance.csv`, `shap_by_segment.csv`, `shap_collinearity.json` | |
| 19 | Dec 5 | Interpretation | Demo suggests actions only for groups that push the risk up by at least 10% of the customer's largest effect | Avoids long, weakly supported action lists (e.g. three service ideas for a +0.04 effect) | `src/scoring.py` (`suggest_actions`), used by `app/streamlit_app.py` | |
| 20 | Dec 10 | Evaluation | Add stage 07 robustness checks (nested CV, 60-candidate search for Random Forest and XGBoost, Logistic Regression without each collinear charge column and with L2 only) on the training set only, and report them as checks, not as a new selection | The test set was already used once (Dec 5); re-selecting after looking at it would leak. Nested CV shows how optimistic the stage 03 scores are; the larger search tests whether tree models lost only for lack of tuning | `scripts/07_robustness_checks.py`, `reports/robustness_results.json`, `reports/tables/robust_*.csv` | |
| 21 | Dec 10 | Interpretation (use) | Demo upload checks columns, values and ranges and names the rows to fix; an empty Total Charges is estimated as tenure × monthly charges; a retention value estimate compares whom to call using the calibrated probabilities and three user-set assumptions (cost per call, share of churners kept, extra months) | A wrong file should give a clear message, not a crash. Calibration makes the sum of probabilities an expected number of churners; the money assumptions are not project results, so the user sets them | `src/scoring.py`, `tests/test_scoring.py` | |

## AI assistance

An AI assistant (Claude, Anthropic) wrote the code, ran the experiments and drafted the report,
slides and demo script in December 2026 from the group's proposal. See Appendix 6.4 of the
report (draft AI Use Declaration) and complete it before submission.
