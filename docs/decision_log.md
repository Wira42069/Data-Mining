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
| 7 | Proposal | Validation | Stratified 80/20 split, seed 42; test set used once per pipeline version (v1 Dec 5, v2 Dec 12; see the honesty note below) | Keeps the 26.5% churn rate in both parts; honest final estimate | `models/train_test_split.json` | |
| 8 | Proposal | Transformation | One-hot + standardisation + SMOTENC inside one pipeline, refitted per fold | Prevents train–test contamination | `src/features.py`, `src/models.py` | |
| 9 | Proposal | Data mining | 6 models x 3 imbalance strategies (KNN has no class weights) = 17 variants | Diverse model families; compare imbalance handling fairly | `src/models.py` | |
| 10 | Dec 4 | Evaluation | **Froze** (v1) precision floor 70%, margin 0.094, ROC-AUC target 0.859, PR-AUC target 0.680, selection rule. *Superseded in v2 by #23 and #26.* | Set from the baseline run only, before any other model was tuned | v1 `reports/frozen_criteria.json` (git history) | |
| 11 | Dec 4 | Data mining | Random search, 20 candidates per variant, refit on recall at the floor | Efficient search with the frozen main metric | `scripts/03_compare_models.py` | |
| 12 | Dec 5 | Evaluation | v1 final model: **Logistic Regression + Original data** (C = 73.9, L1 penalty), the top CV variant (recall at the floor 0.528 ± 0.095) | It is both the best variant and the most interpretable; its gain over the untuned LR benchmark (+0.005) is far below the frozen margin, so no complex model clearly won | `reports/tables/selection.csv`, `reports/test_results.json` | |
| 13 | Dec 4 | Evaluation | Platt calibration on out-of-fold scores; High-risk threshold where OOF precision = 70% | Realistic probabilities for the demo; threshold fixed before testing | `src/final_model.py` | |
| 14 | Dec 4 | Interpretation | Show SHAP local explanations for two hypothetical customers only | No row-level data in the report or repository | `src/profiles.py` | |
| 15 | Dec 4 | Evaluation | v1: keep Gender and Senior Citizen in the frozen model; report subgroup results and an ablation. *Reversed in v2 by #22.* | The proposal asked to check, not to drop in advance | `reports/tables/test_subgroups.csv`, `sensitive_ablation_cv.csv` | |
| 16 | Dec 4 | Data mining | Cache every tuned variant and retry in one process if a worker crashes | A low-memory crash (Windows access violation in libsvm) lost a 20-minute run; the cache makes the stage resumable | `scripts/03_compare_models.py`, `models/cv_cache/` | |
| 17 | Dec 4 | Evaluation | Add a paired fold-by-fold comparison with the LR benchmark as supporting evidence only | The frozen margin (0.094) is large because the metric is noisy per fold; paired differences remove shared fold noise. Added after the baseline freeze and before the test set was used; it does not change the frozen rule | `reports/tables/paired_fold_comparison.csv` | |
| 18 | Dec 5 | Interpretation | Report SHAP per attribute group (8 groups in v1, 6 in v2, `config.FEATURE_GROUPS`) instead of per attribute; show direction as mean group SHAP per customer segment | Monthly Charges is almost the sum of the service prices (R² = 0.9988) and tenure correlates with Total Charges (r = 0.83), so per-attribute SHAP values offset each other (Monthly Charges alone looked strongest). Group sums are exact because SHAP is additive. The model itself is unchanged | `reports/tables/shap_group_importance.csv`, `shap_by_segment.csv`, `shap_collinearity.json` | |
| 19 | Dec 5 | Interpretation | Demo suggests actions only for groups that push the risk up by at least 10% of the customer's largest effect | Avoids long, weakly supported action lists (e.g. three service ideas for a +0.04 effect) | `src/scoring.py` (`suggest_actions`), used by `app/streamlit_app.py` | |
| 20 | Dec 10 | Evaluation | Add stage 07 robustness checks (nested CV, 60-candidate search for Random Forest and XGBoost, Logistic Regression without each collinear charge column and with L2 only) on the training set only, and report them as checks, not as a new selection | The test set was already used once (Dec 5); re-selecting after looking at it would leak. Nested CV shows how optimistic the stage 03 scores are; the larger search tests whether tree models lost only for lack of tuning | `scripts/07_robustness_checks.py`, `reports/robustness_results.json`, `reports/tables/robust_*.csv` | |
| 21 | Dec 10 | Interpretation (use) | Demo upload checks columns, values and ranges and names the rows to fix; an empty Total Charges is estimated as tenure × monthly charges; a retention value estimate compares whom to call using the calibrated probabilities and three user-set assumptions (cost per call, share of churners kept, extra months) | A wrong file should give a clear message, not a crash. Calibration makes the sum of probabilities an expected number of churners; the money assumptions are not project results, so the user sets them | `src/scoring.py`, `tests/test_scoring.py` | |

## Version 2 (December 11): fixes after a code review, full clean re-run

A review of the v1 code found statistical and pipeline bugs (#24-#26 below) and two
modelling choices worth changing (#22, #23). Because the bugs affect every model, all
stages 02-07 were re-run from scratch with the same 80/20 split and seed
(`python scripts/run_all.py --refreeze --fresh`).

**Honesty note.** The v1 test set was already used once (Dec 5, test recall at the floor
0.452, ROC-AUC 0.848). v2 evaluates the same test set a second time. Every v2 change is
justified by training-set evidence or by a code bug, never by the v1 test result, and the
report states both results. The v2 test figures are therefore slightly less "untouched"
than a first look would be.

| # | Date (2026) | Stage | Decision | Reason | Evidence / file | Owner |
|---|---|---|---|---|---|---|
| 22 | Dec 11 | Selection | The model uses **16 of the 19 attributes**: Monthly Charges, Gender and Senior Citizen are kept in the data (EDA, the demo's bill estimate, fairness checks) but not used by the classifier | Monthly Charges is almost exactly the sum of the service prices (R² = 0.9988 on the training set; v1 LR gave it a coefficient of -2.011 that the service coefficients offset). Removing Gender and Senior Citizen in the v1 training-CV ablation changed recall at the floor by only -0.009 (0.528 to 0.519; fold SD 0.095) and left PR-AUC/ROC-AUC unchanged, so they add fairness risk without measurable benefit | v1 `sensitive_ablation_cv.csv`, `shap_collinearity.json` (git history); v2 stage 06 reverse ablation and stage 07 "+ Monthly Charges" check | |
| 23 | Dec 11 | Evaluation | Minimum improvement margin fixed at **0.02** (2 points of recall at the floor) instead of max(0.02, fold SD) | The v1 fold SD (0.094) made almost every variant a "tie" with the benchmark, so the rule could not tell models apart; paired fold differences (#17) and nested CV (#20) now carry the noise question | `reports/frozen_criteria.json`, `src/config.py` | |
| 24 | Dec 11 | Transformation | **Scale numerics before SMOTENC**: pipeline is scale → [SMOTENC] → one-hot → classifier for every variant and both baselines | v1 ran SMOTENC on unscaled data, so Total Charges (SD about $2,280) dominated its neighbour distance and the synthetic churners were built from customers with similar total bills only | `src/features.py`, `src/models.py`, `tests/test_features_and_explain.py` | |
| 25 | Dec 11 | Evaluation | High-risk threshold: among thresholds with the same (highest) recall, take the **highest** | v1 took the first, i.e. the lowest, which flags extra customers for no extra churners caught | `src/metrics.py`, `tests/test_metrics.py` | |
| 26 | Dec 11 | Evaluation | Selection rule now **applies** the frozen ROC-AUC and PR-AUC targets as an eligibility filter before the margin and interpretability steps (fallback reported if none qualifies) | v1 froze the targets but did not use them in the rule | `src/selection.py`, `reports/tables/selection.csv` | |
| 27 | Dec 11 | Data mining | Search budget grows with the search space: 20 candidates (LR), 25 (DT, KNN, SVM), 30 (RF), 40 (XGBoost) | v1 gave every model 20 candidates; the v1 60-candidate check showed tree ensembles can gain from more tuning | `src/config.py` (`N_ITER_BY_MODEL`) | |
| 28 | Dec 11 | Evaluation | Test-set statistics: unstratified bootstrap (single-class draws skipped); calibration metrics (Brier, log loss, ECE, slope, intercept); Hanley-McNeil test of ROC-AUC against the target; subgroup CIs and two-proportion z-tests; risk-tier table; error analysis; model coefficients | A stratified bootstrap understates uncertainty; the fairness check needs significance, not just point estimates | `src/metrics.py`, `scripts/04_select_and_test.py` | |
| 29 | Dec 11 | Interpretation | SHAP reference: the full training-set mean for Logistic Regression (exact), 500 rows for tree models; 6 attribute groups (no Gender / Senior groups, Monthly Charges no longer a model input) | v1 used 100 random rows for every model | `src/explain.py` | |
| 30 | Dec 11 | Evaluation | Nested CV chooses the imbalance strategy **inside** the inner loop (12 candidates per strategy) and audits the whole procedure with the frozen selection rule | v1 nested CV fixed each model's strategy from the stage 03 results, which leaked the outer folds into that choice | `scripts/07_robustness_checks.py` | |
| 31 | Dec 11 | Interpretation (use) | Demo: no demographic inputs; dropdowns cannot create impossible service combinations; the monthly bill is estimated from a fitted price list (phone $20, extra lines $5, DSL $25, fibre $50, each add-on $5, each streaming service $10); Low-risk customers get no call; the value estimate has six user-set assumptions (call cost, offer cost, margin, save rate, months kept, share of loyal customers who take the offer) | The model no longer needs Monthly Charges, and the v1 value formula ignored wasted offers to loyal customers and the profit margin | `src/scoring.py`, `config.SERVICE_PRICES`, `app/streamlit_app.py` | |
| 32 | Dec 12 | Evaluation | Keep the stage 04 selection (Logistic Regression + Original data) although stage 07 nested CV puts XGBoost 0.023 ahead; report this as a caveat in the report, slides, README and demo script | Stage 07 is a check, not a new selection (#20): re-selecting after the test set has been seen would leak. The lead is just over the 0.02 margin and well inside the fold SD (0.08-0.09), and the whole selection procedure scored 0.492 against 0.496 for always using LR | `reports/robustness_results.json`, `reports/tables/robust_nested_*.csv` | |
| 33 | Dec 12 | Evaluation | Report criterion 3 (AUC targets) as met in CV only: the test ROC-AUC and PR-AUC are below the targets | The targets were defined on CV means, but the test values (0.849, 0.647) miss them; saying "met" without that note would overstate the result | `reports/test_results.json` (`test_roc_auc_vs_target`) | |

## Version 2 results (December 11-12)

**Run.** `python scripts/run_all.py --refreeze --fresh` with `CHURN_N_JOBS=1` on a 16 GB laptop.
Stage 03 failed once with a `MemoryError` (Random Forest + SMOTENC, Windows commit limit
reached while other programs were open). The run was resumed with `--from 3`: the 7
finished variants were read from `models/cv_cache/` and the rest were tuned again from
the same seed, so the results are the same as an uninterrupted run would give. XGBoost +
SMOTENC hit the same error once and was retried in one process automatically (#16).
Compute time: stages 00-02 about 20 s, stage 03 about 1.7 h, stage 04 9 min, stages
05-06 about 1 min, stage 07 about 1.7 h; about 3.5 h in total.

**Selection (stage 04).** 7 of the 17 variants met both AUC targets. The top one was
Logistic Regression + Original data (recall at the floor 0.524 ± 0.068; C = 0.216, L1
penalty), only +0.005 above the untuned LR benchmark (0.519), so criterion 2 (beat LR
by the 0.02 margin) was **not met**. Best other model: Random Forest + Original data
(0.514). The rule picked the top variant directly.

**Test set (second use).**

| | v1 (Dec 5, 19 attributes) | v2 (Dec 12, 16 attributes) |
|---|---|---|
| Recall at the floor (best cut-off on the test set) | 0.452 | 0.471 (95% CI 0.265-0.603) |
| ROC-AUC | 0.848 | 0.849 (95% CI 0.826-0.869) |
| PR-AUC | | 0.647 (95% CI 0.595-0.698) |
| Precision / recall at the frozen threshold (0.552) | | 0.675 / 0.505 (189 of 280 flagged) |
| Calibration | | Brier 0.136, ECE 0.031, slope 0.94 |

The v1-v2 differences are well inside the confidence intervals; the comparison is
descriptive only. Test ROC-AUC and PR-AUC are **below** the targets frozen from CV
(0.859 and 0.680); the ROC-AUC shortfall is not significant (Hanley-McNeil z = -0.76).

**Fairness (stage 06).** No significant precision or recall gap by gender or senior
status (smallest p = 0.25). Seniors are flagged more often (34% against 17%) because they
churn more (44% against 23%), and the model ranks them less well (ROC-AUC 0.775 against
0.853). Adding Gender and/or Senior Citizen back changes CV recall at the floor by at
most 0.001.

**Robustness (stage 07, training set only).** Nested CV: XGBoost 0.518, LR 0.496
(+0.023, #32); stage 03 scores were optimistic by 5.6 points on average. The frozen rule
applied inside each outer fold chose RF twice, XGBoost twice and LR once and scored
0.492. A 60-candidate search lifted XGBoost by 2.3-2.5 points (best 0.538), above LR's
0.524 but within the margin; Random Forest did not change. Adding Monthly Charges,
removing Total Charges or using an L2 penalty moved LR by at most 0.005.

**Recommendation wording.** With the demo's illustrative value assumptions, calling the
High and Medium tiers earns more than the High tier alone, but the assumptions are not
measured costs. The report and slides therefore recommend starting with the High-risk
list and extending it once the team's real costs and save rate are known.

## AI assistance

An AI assistant (Claude, Anthropic) wrote the code, ran the experiments and drafted the report,
slides and demo script in December 2026 from the group's proposal. See Appendix 6.4 of the
report (draft AI Use Declaration) and complete it before submission.
