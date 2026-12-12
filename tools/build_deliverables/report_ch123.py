"""Cover page and Chapters 1-3 of the final report (text that does not depend on test results).

Cross-references are written as {fig:key} / {tab:key} / {eq:key} tokens and resolved by
Report.save(), so forward references work. Inside f-strings the braces are doubled.
"""
from docx.shared import Pt

TITLE = "Telecom Customer Churn Classification Using the IBM Telco Customer Churn Dataset for Retention Support"

# v1 results (December 5, 2026) quoted in the revision history; from the v1 test_results.json in git history.
V1 = {"variant": "Logistic Regression | Original data", "cv_recall": 0.528, "cv_std": 0.095,
      "test_recall": 0.452, "test_roc": 0.848, "margin": 0.094, "n_features": 19, "n_encoded": 40}


def cover(R, ctx):
    d = R.doc
    for _ in range(2):
        d.add_paragraph()
    R.p("BINUS UNIVERSITY", align="center", size=14).runs[0].bold = True
    R.p("School of Computer Science", align="center", size=12)
    R.p("COMP6140001 – Data Mining  ·  Final Project", align="center", size=12)
    d.add_paragraph()
    t = R.p("FINAL PROJECT REPORT", align="center", size=13)
    t.runs[0].bold = True
    para = R.p(TITLE, align="center", size=20)
    para.runs[0].bold = True
    para.runs[0].font.name = "Cambria"
    para.paragraph_format.space_after = Pt(4)
    R.p("Customer Churn Intervention System", align="center", size=13).runs[0].italic = True
    d.add_paragraph()
    R.p("Group members", align="center", size=12).runs[0].bold = True
    R.table("cover", None,
            ["No.", "Full name", "Student ID (NIM)", "Role in the project"],
            [[str(i), "[Full name]", "[NIM]", "[e.g. data preparation, modelling, demo, report]"] for i in range(1, 6)],
            widths_cm=[1.2, 5.6, 3.6, 5.6], font_size=10)
    d.add_paragraph()
    R.p("Class: [LA01 / LB01 / LC01 / LD01]   ·   Academic Year 2026/2027, Odd Term", align="center", size=11)
    R.p("Campus: [Kemanggisan / Alam Sutera]", align="center", size=11)
    R.p("December 2026", align="center", size=11)


def front_matter(R, ctx):
    R.page_break()
    R.p("Executive Summary", size=16).runs[0].bold = True
    for text in ctx["executive_summary"]:
        R.p(text)
    R.page_break()
    R.p("Table of Contents", size=16).runs[0].bold = True
    R.toc()
    R.page_break()
    R.p("List of Figures", size=16).runs[0].bold = True
    R.list_of_figures()
    R.p("")
    R.p("List of Tables", size=16).runs[0].bold = True
    R.list_of_tables()


# ---------------------------------------------------------------------------
def chapter1(R, ctx):
    R.set_chapter(1)
    R.h1("Chapter 1  Introduction")
    R.h2("1.1 Background")
    R.p("Customer churn is the loss of customers who stop using a company's service or move to a competitor. "
        "For a subscription business such as a telecommunications provider, each lost customer removes a stream of "
        "recurring monthly revenue, and the business must spend on marketing and onboarding to replace them. "
        "Keeping an existing customer is generally cheaper than winning a new one: Gallo (2014) summarises studies that "
        "put acquisition at five to 25 times the cost of retention, depending on the industry. The size of the gap "
        "varies by business, but the direction makes churn prevention a priority for retention teams "
        "(Saleh & Saha, 2023).")
    R.p("Retention budgets are limited. A retention team can only call, discount or upgrade a fraction of its "
        "customers each quarter, so it needs to know __which__ customers are most likely to leave. Data mining "
        "can answer this question by learning, from historical records, the patterns that separate customers who "
        "left from customers who stayed, and by turning those patterns into a churn risk score for every customer. "
        "Churn prediction is one of the most studied applications of classification in marketing (Verbeke et al., "
        "2012; De Caigny et al., 2018).")
    R.h2("1.2 Case Study and Problem Statement")
    R.p("The case study uses the IBM Telco Customer Churn sample dataset (Macko, 2019), which describes a fictional "
        "telecommunications company that provided home phone and internet services to "
        f"{ctx['rows']:,} customers in California during one quarter. In that quarter "
        f"{ctx['churned']:,} customers ({ctx['churn_rate']:.1%}) left the company. We take the role of a data analyst "
        "supporting the company's retention team.")
    R.p("The decision we support is: __which customers should the retention team contact this quarter?__ "
        "The two possible errors have different costs:")
    R.bullets([
        "**Missed churner (false negative):** a customer who leaves without being contacted. The company loses that "
        "customer's future revenue.",
        "**Wasted offer (false positive):** a customer who is contacted and given an offer but would have stayed "
        "anyway. The company wastes the cost of the call and the discount.",
    ])
    R.p("Because the team cannot afford to spend most of its budget on customers who would have stayed, we evaluate "
        "every model with the same business rule: rank customers by predicted risk and flag them from the top down "
        f"while at least {ctx['floor']:.0%} of flagged customers are real churners (a precision floor). The best model "
        "is the one that catches the largest share of all churners (recall) under that rule.")
    R.p("This leads to four research questions:")
    R.bullets([
        "**RQ1.** Which of six classification models, combined with three ways of handling class imbalance, "
        f"identifies the most churners while keeping precision at or above {ctx['floor']:.0%}?",
        "**RQ2.** Does the best model beat simple baselines (a random dummy model and a plain Logistic Regression) "
        "by more than a frozen minimum margin, and is the gain larger than the natural variation between "
        "cross-validation folds?",
        "**RQ3.** Which customer attributes drive the predicted churn risk, and how can the retention team act on them?",
        "**RQ4.** Does the model flag or miss customers at different rates by gender or age group, even though it "
        "does not use these attributes?",
    ])
    R.h2("1.3 Objectives")
    R.p("Each objective is written so that it can be checked as met or not met at the end of the project, and is "
        "linked to a stage of the Knowledge Discovery in Databases (KDD) process (Fayyad et al., 1996). Objectives "
        "O1 to O4 come from the proposal; O5 was added when the robustness and fairness checks were designed.")
    R.table("objectives", "Project objectives, KDD stages and how each is checked.",
            ["ID", "Objective", "KDD stage", "Check"],
            [["O1", "Build one reproducible, leakage-free preprocessing pipeline (cleaning, scaling, resampling, "
                    "encoding) fitted on training data only.", "Selection, Preprocessing, Transformation",
              "Pipeline code runs end to end; split happens first; resampling only inside training folds; "
              "automated tests pass."],
             ["O2", "Train and tune six classifiers under three imbalance strategies plus a dummy baseline, "
                    "with identical splits and metrics.", "Data Mining",
              "One table reports recall at the precision floor, PR-AUC, ROC-AUC, precision, recall and F1 "
              "(mean and SD over five folds) for every variant."],
             ["O3", "Show whether the best model beats the dummy baseline and Logistic Regression on the main "
                    "metric by more than the frozen margin.", "Evaluation",
              "Gain over Logistic Regression compared with the frozen margin, the fold-to-fold SD and the paired "
              "fold differences."],
             ["O4", "Explain the final model with SHAP and present it in a Streamlit demo.", "Interpretation",
              "SHAP global and local explanations; demo runs without errors and shows risk and top factors."],
             ["O5", "Check that the conclusions hold up: nested cross-validation, a larger search budget, "
                    "attribute checks, and a subgroup comparison by gender and age group.", "Evaluation",
              "Robustness results agree with the selection; no significant subgroup gap at the 5% level."]],
            widths_cm=[1.0, 6.4, 3.4, 5.2], font_size=9)
    R.h2("1.4 Scope and Limitations")
    R.p("**In scope:** data preparation, model training and comparison, robustness checks on the training data, "
        "evaluation on a held-out test set, explanation of the chosen model, and a prototype demo application.")
    R.p("**Out of scope:** live deployment, real retention campaigns, time-based churn analysis (the data has no time "
        "dimension) and external datasets. Money is not a project result: the precision floor stands in for the "
        "retention budget, and the demo's value estimate only applies assumptions that the user types in.")
    R.p("The dataset describes a fictional company, covers one region and one quarter, and was taken after some "
        "customers had already left. Our models therefore classify customers within this snapshot; they are not a "
        "forecast of a future quarter. These limits are discussed again in Chapter 5.")

    R.h2("1.5 Implementation Plan and Milestones")
    R.p("The proposal planned six phases over about nine weeks, from 19 October to 20 December 2026, each needing "
        "the previous one to be finished. {tab:plan} compares that plan with what actually happened, using the dates "
        "in the project's decision log (docs/decision_log.md). Work started later than planned and was compressed "
        "into early December. The final week, which the proposal reserved for testing and review, was used for a "
        "code review that found pipeline bugs, followed by a full clean re-run (version 2, Section 3.13).")
    R.table("plan", "Planned and actual milestones.",
            ["Phase", "Main activities", "Planned (2026)", "Actual (2026)", "Output"],
            [["0. Proposal", "Problem, dataset, method, evaluation design", "Due Oct 18",
              "Dataset chosen Oct 12; proposal submitted", "Project proposal"],
             ["1. Selection and understanding", "Explore the data, check missing values and issues", "Oct 19–25",
              "Dec 4", "Stage 00–01 scripts, EDA figures"],
             ["2. Cleaning and preprocessing", "Clean, split, build the leakage-free pipeline", "Oct 26 – Nov 8",
              "Dec 4", "Stage 02, frozen criteria (v1)"],
             ["3. Model training", "Six models × three imbalance strategies, tuning", "Nov 9–29", "Dec 4–5",
              "Stage 03 comparison"],
             ["4. Evaluation", "Select the model, test once, SHAP", "Nov 30 – Dec 6", "Dec 5",
              "Stages 04–06, v1 results"],
             ["5. Demo and documentation", "Streamlit demo, report, slides", "Dec 7–13", "Dec 5–10",
              "Demo app, stage 07 robustness checks"],
             ["6. Testing and final review", "Fix errors, check all files", "Dec 14–20", "Dec 10–12",
              "Code review, v2 re-run, automated tests, final deliverables"]],
            widths_cm=[3.2, 4.4, 2.4, 2.8, 3.2], font_size=8.5)
    R.p("The proposal's backup plan (reduce tuning and keep the demo simple if time ran short) was not needed. "
        "The main practical risk turned out to be memory: the laptop used for the experiments ran out of memory "
        "during the parallel searches, so every stage was changed to run single-threaded, to cache each finished "
        "model variant and to resume after an interruption.")

    R.h2("1.6 Report Organisation")
    R.p("Chapter 2 explains the concepts and models used, current research trends and related studies. Chapter 3 "
        "describes the data, the attribute selection, the preprocessing steps, the validation design, the evaluation "
        "rules that were frozen before tuning, and the changes between the two versions of the pipeline. Chapter 4 "
        "explains the implementation and compares all models, then reports the test-set evaluation, the SHAP "
        "explanations, the fairness and robustness checks, and the demo. Chapter 5 summarises the findings and gives "
        "recommendations. Chapter 6 (Appendix) contains the public links to the slides, dataset and source code, "
        "together with run instructions.")


# ---------------------------------------------------------------------------
def chapter2(R, ctx):
    R.set_chapter(2)
    R.h1("Chapter 2  Theoretical Basis")

    R.h2("2.1 Data, Data Warehouses and the Analytical Data Set")
    R.p("**Data objects and attributes.** A data set is a collection of data objects (here, customers), each "
        "described by attributes (Han, Kamber & Pei, 2011). Attributes have types that decide how they can be "
        "processed: __nominal__ attributes name categories without order (Payment Method), __binary__ attributes have "
        "two states (Partner: Yes/No), __ordinal__ attributes have a meaningful order (Contract: month-to-month, one "
        "year, two year) and __numeric__ attributes are measured quantities (Tenure Months, Total Charges). The type "
        "decides the encoding in Section 2.3 and the distance used by SMOTE-NC and KNN.")
    R.p("**Data warehouses.** Operational systems (billing, CRM, network) are built to record transactions, not to "
        "analyse them. A data warehouse collects their data into one store that is subject-oriented, integrated, "
        "time-variant and non-volatile, so that it can support decisions (Han et al., 2011). Kimball and Ross "
        "(2013) organise a warehouse as a __dimensional model__: __fact tables__ hold measurements of a business "
        "process (for example, one row per customer per billing month with the amount charged), and __dimension "
        "tables__ describe the context of each fact (customer, contract, service package, payment method, date). "
        "A fact table joined to its dimensions forms a __star schema__. Online analytical processing (OLAP) "
        "operations such as roll-up (aggregate to a coarser level) and drill-down (split into finer groups) are "
        "run on this structure.")
    R.p("**From warehouse to mining table.** Classification algorithms need one row per object, so analysts "
        "build a flat analytical data set from the warehouse. The IBM file is such a table. Tenure Months and "
        "Total Charges are aggregates of a monthly billing fact table, while Contract, the services and Payment "
        "Method are dimension attributes as of the snapshot date. The churn-rate tables in Section 4.2 are OLAP "
        "roll-ups of churn by one dimension at a time. Two consequences follow. First, the snapshot keeps only "
        "the latest state of each dimension, so changes such as a recent plan downgrade are lost. Second, without "
        "the date dimension the data cannot support forecasting of a future quarter. A real deployment would build "
        "the mining table from the warehouse at a fixed cut-off date and take the churn label from the following "
        "period (Section 5.4).")

    R.h2("2.2 Knowledge Discovery in Databases (KDD)")
    R.p("Fayyad, Piatetsky-Shapiro and Smyth (1996) describe knowledge discovery in databases as the non-trivial process "
        "of identifying valid, novel, potentially useful and understandable patterns in data. Data mining is one step "
        "of that process, not the whole of it. The process has five main stages:")
    R.bullets([
        "**Selection** – understand the application domain and choose the target data.",
        "**Preprocessing** – clean the data: handle missing values, errors and inconsistencies.",
        "**Transformation** – convert the data into a form suitable for mining, for example by encoding and scaling.",
        "**Data mining** – apply algorithms (here, classification) to extract patterns or models.",
        "**Interpretation / evaluation** – judge whether the patterns are valid and useful and turn them into knowledge.",
    ])
    R.p("The process is iterative: results of a later stage often send the analyst back to an earlier one. "
        "This project follows these stages in order; Chapter 3 maps each stage to a script in the source code. "
        "The project also iterated once: a review after the first full run sent it back to the selection and "
        "transformation stages (Section 3.13).")

    R.h2("2.3 Data Preprocessing and Transformation")
    R.p("Real data usually contains missing values, inconsistent formats and attributes measured on different scales "
        "(Han et al., 2011). Four preprocessing ideas are central to this project.")
    R.p("**One-hot encoding.** Most classifiers need numeric input. A categorical attribute with k levels, such as "
        "Contract (month-to-month, one year, two year), is replaced by k binary indicator columns. Yes/No attributes "
        "need only one indicator column.")
    R.p("**Standardisation.** Distance-based models (KNN, SVM), distance-based oversampling (SMOTE) and regularised "
        "linear models are sensitive to the scale of each attribute. Standardisation rescales a numeric attribute x "
        "to mean 0 and standard deviation 1:")
    R.equation("z = (x − μ) / σ", "zscore")
    R.p("where μ and σ are estimated from the training data only.")
    R.p("**Redundant attributes.** An attribute that is (almost) a function of other attributes adds no new "
        "information but can make a model unstable: a linear model can give it a large coefficient that the related "
        "attributes cancel out, and explanations then split one effect across several attributes (Han et al., 2011). "
        "Redundancy can be detected with correlation coefficients or by regressing one attribute on the others "
        "(a coefficient of determination R² close to 1 means it is redundant).")
    R.p("**Data leakage.** Leakage happens when information that would not be available at prediction time reaches the "
        "model during training. It produces optimistic results that do not hold in practice. Two forms matter here: "
        "__target leakage__, where a predictor is derived from the outcome (for example a churn reason that only exists "
        "for customers who left), and __train–test contamination__, where statistics such as scaling parameters or "
        "synthetic samples are computed using validation or test rows. Wrapping every data-dependent step inside one "
        "pipeline that is refitted on each training fold prevents the second form (Pedregosa et al., 2011; "
        "Scikit-learn developers, n.d.).")

    R.h2("2.4 Class Imbalance")
    R.p(f"In this dataset only {ctx['churn_rate']:.1%} of customers churned. When one class is much smaller, a classifier "
        "can reach high accuracy by mostly predicting the majority class while missing the cases that matter. "
        "Burez and Van den Poel (2009) show that this is the normal situation in churn prediction and compare "
        "sampling and cost-sensitive remedies. Three common responses are compared in this project.")
    R.p("**Training on the original distribution** keeps the data as it is and relies on choosing a good decision "
        "threshold later. It is the reference point.")
    R.p("**SMOTE (Synthetic Minority Over-sampling Technique)** creates new minority examples by interpolating "
        "between a minority example x and one of its k nearest minority neighbours x̂ (Chawla et al., 2002):")
    R.equation("x_new = x + λ · (x̂ − x),   λ ~ Uniform(0, 1)", "smote")
    R.p("Standard SMOTE assumes all attributes are continuous. Our data is mostly categorical, so we use "
        "**SMOTE-NC** (nominal and continuous), described in the same paper and implemented in imbalanced-learn "
        "(Lemaître et al., 2017): continuous attributes are interpolated as above, while each categorical attribute "
        "of the synthetic example takes the value that occurs most often among the k nearest neighbours. Because "
        "the neighbours are found with a distance, the numeric attributes must be standardised first, otherwise "
        "the attribute with the largest range decides who the neighbours are. SMOTE balances the training data "
        "but can create unrealistic examples and distorts predicted probabilities, so it must only be applied to "
        "training folds.")
    R.p("**Class weighting** keeps the data unchanged but increases the penalty for misclassifying the minority "
        "class. With 'balanced' weights each class c receives weight w_c = n / (K · n_c), where n is the number of "
        "examples, K the number of classes and n_c the size of class c. XGBoost uses the equivalent parameter "
        "scale_pos_weight = n_negative / n_positive.")

    R.h2("2.5 Classification Models")
    R.p("Classification learns a function that assigns a class label (here: churn or stay) to a record described by "
        "attributes. We compare six models from four families so that the comparison covers different assumptions "
        "about how attributes relate to churn.")
    R.h3("2.5.1 Logistic Regression (linear)")
    R.p("Logistic Regression models the log-odds of churn as a linear combination of the attributes and maps it to a "
        "probability with the logistic (sigmoid) function:")
    R.equation("P(churn | x) = 1 / (1 + e^−(β₀ + β₁x₁ + … + β_px_p))", "logit")
    R.p("The coefficients β are estimated by maximising the (penalised) likelihood. An L2 penalty shrinks all "
        "coefficients; an L1 penalty can set some to exactly zero. The strength is controlled by C (smaller C means "
        "a stronger penalty). Each coefficient has a direct interpretation as a change in log-odds, which makes the "
        "model easy to explain (Hosmer, Lemeshow & Sturdivant, 2013). Its weakness is that it cannot capture "
        "interactions or non-linear effects unless they are added by hand.")
    R.h3("2.5.2 Decision Tree (tree-based)")
    R.p("A decision tree (CART) splits the data recursively on the attribute and threshold that make the resulting "
        "groups as pure as possible. Purity is measured with Gini impurity or entropy:")
    R.equation("Gini = 1 − Σ_k p_k²        Entropy = − Σ_k p_k · log₂ p_k", "gini")
    R.p("where p_k is the share of class k in a node. Trees are easy to read and capture interactions, but a deep tree "
        "overfits; maximum depth and minimum samples per leaf limit its growth (Breiman et al., 1984).")
    R.h3("2.5.3 Random Forest (bagging ensemble)")
    R.p("A random forest trains many decision trees, each on a bootstrap sample of the data and with a random subset "
        "of attributes considered at each split, and averages their votes (Breiman, 2001). Averaging many "
        "decorrelated trees reduces variance, so a forest usually generalises much better than a single tree, at the "
        "cost of interpretability. Lemmens and Croux (2006) showed early that bagged and boosted trees predict "
        "churn better than a single logistic model on a large wireless-carrier dataset.")
    R.h3("2.5.4 Support Vector Machine (kernel / distance-based)")
    R.p("A support vector machine finds the hyperplane that separates the classes with the largest margin, allowing "
        "some violations controlled by the penalty C (Cortes & Vapnik, 1995). With the radial basis function (RBF) "
        "kernel it can separate classes with curved boundaries:")
    R.equation("K(x, x′) = exp(−γ · ‖x − x′‖²)", "rbf")
    R.p("The SVM output is a signed distance from the boundary (a margin score), not a probability; a calibration step "
        "is needed if probabilities are required.")
    R.h3("2.5.5 K-Nearest Neighbours (instance-based)")
    R.p("KNN stores the training data and classifies a new customer by the majority class among its k closest "
        "training customers, optionally weighting closer neighbours more (Cover & Hart, 1967). Distances use the "
        "Minkowski metric with p = 1 (Manhattan) or p = 2 (Euclidean). KNN needs scaled inputs and becomes slow to "
        "predict on large datasets because every prediction searches the training data.")
    R.h3("2.5.6 XGBoost (boosting ensemble)")
    R.p("Gradient boosting builds trees one after another, each new tree correcting the errors of the current "
        "ensemble. XGBoost (Chen & Guestrin, 2016) adds regularisation to the objective it minimises:")
    R.equation("Obj = Σ_i l(y_i, ŷ_i) + Σ_t Ω(f_t),     Ω(f) = γT + ½ λ ‖w‖²", "xgb")
    R.p("where l is the log-loss, T is the number of leaves of a tree and w its leaf weights. Learning rate, tree depth, "
        "subsampling and the regularisation terms control overfitting. Boosted trees are often among the strongest "
        "models on tabular data (Grinsztajn et al., 2022), but they are harder to explain without tools such as SHAP.")
    R.h3("2.5.7 Baselines")
    R.p("A model is only useful if it beats simple alternatives. The **dummy (stratified) classifier** predicts churn "
        f"at random with the training churn rate ({ctx['churn_rate']:.1%}); it represents having no model at all. "
        "**Plain Logistic Regression** with default settings and no imbalance handling is the simple benchmark that "
        "more complex models must beat by a meaningful margin.")

    R.h2("2.6 Model Validation and Hyperparameter Tuning")
    R.p("A model must be judged on data it was not trained on. We hold out a stratified test set that is used only "
        "at the very end. Within the training set we use **stratified k-fold cross-validation** (Kohavi, 1995): "
        "the data is split into k folds with the same churn rate; each fold is used once for validation while the "
        "model is trained on the other k − 1 folds. The mean of the k scores estimates performance and their standard "
        "deviation shows how stable it is. When two models are scored on the same folds, the **paired** per-fold "
        "differences remove the part of the fold-to-fold variation that both models share.")
    R.p("Hyperparameters (settings such as tree depth or C) are chosen with **random search** (Bergstra & Bengio, 2012): "
        "a fixed number of candidate settings is sampled from a defined search space and each is scored with "
        "cross-validation. Random search explores large spaces more efficiently than an exhaustive grid.")
    R.p("**Selection bias and nested cross-validation.** If the same folds are used both to tune a model and to "
        "report its score, the reported score is optimistic, and the more candidates are tried the larger the bias "
        "(Cawley & Talbot, 2010). **Nested cross-validation** removes it: an outer loop holds out one fold at a time, "
        "and the whole tuning procedure runs in an inner loop on the remaining folds only. The outer scores then "
        "estimate the performance of the __procedure__, including its choices.")

    R.h2("2.7 Evaluation Metrics")
    R.p("For a churn model the positive class is 'churn'. The confusion matrix counts true positives (TP, churners "
        "flagged), false positives (FP, stayers flagged), false negatives (FN, churners missed) and true negatives "
        "(TN). From these:")
    R.equation("Precision = TP / (TP + FP)       Recall = TP / (TP + FN)       F1 = 2 · P · R / (P + R)", "prf")
    R.p("**Precision** is the share of flagged customers who really churn: the efficiency of the retention budget. "
        "**Recall** is the share of all churners the team reaches: how much churn it can try to prevent. "
        "**F1** is their harmonic mean at one threshold.")
    R.p(f"**Accuracy** is misleading here: a model that predicts 'stays' for everyone is right {1 - ctx['churn_rate']:.1%} "
        "of the time yet catches no churners.")
    R.p("Precision, recall and F1 depend on the chosen threshold. Two threshold-free measures summarise how well a "
        "model ranks customers. The **ROC curve** plots recall (true positive rate) against the false positive rate at "
        "every threshold; **ROC-AUC** is the probability that a random churner gets a higher score than a random "
        "non-churner. The **precision–recall (PR) curve** plots precision against recall; its area, estimated by "
        "average precision (**PR-AUC**), focuses on the minority class. Saito and Rehmsmeier (2015) show that PR plots "
        "are more informative than ROC plots on imbalanced data, because ROC can look good even when precision is low.")
    R.p("**Recall at a precision floor** (our main metric) reads one point off the PR curve: the highest recall that "
        f"any threshold achieves while precision stays at or above the floor ({ctx['floor']:.0%}). It matches how the "
        "retention team would use the model: work down the ranked list while the call list stays efficient enough.")
    R.p("**Cumulative gains** show the share of all churners reached when the top x% of customers by risk are "
        "contacted; **lift** divides that share by x.")
    R.p("**Uncertainty.** **Bootstrap confidence intervals** (Efron & Tibshirani, 1993) recompute a test metric on "
        "many resamples, drawn with replacement, of the test customers; the 2.5th and 97.5th percentiles form a 95% "
        "interval. To test whether a test ROC-AUC A is above a target A₀, Hanley and McNeil (1982) give its standard "
        "error from the numbers of churners n₁ and non-churners n₂:")
    R.equation("SE(A) = √[ (A(1 − A) + (n₁ − 1)(Q₁ − A²) + (n₂ − 1)(Q₂ − A²)) / (n₁ n₂) ],   "
               "Q₁ = A / (2 − A),  Q₂ = 2A² / (1 + A)", "hanley")
    R.p("and z = (A − A₀) / SE(A) is compared with the standard normal distribution. To compare a rate (for example "
        "the share of customers flagged) between two groups with k₁ of n₁ and k₂ of n₂, the two-proportion z-test uses "
        "the pooled rate p̂ = (k₁ + k₂) / (n₁ + n₂):")
    R.equation("z = (k₁/n₁ − k₂/n₂) / √[ p̂ (1 − p̂) (1/n₁ + 1/n₂) ]", "ztest")

    R.h2("2.8 Probability Calibration")
    R.p("A model is calibrated when, among customers given a 30% churn probability, about 30% actually churn. "
        "Oversampling and class weights deliberately shift a model's scores upwards, and SVM scores are not "
        "probabilities at all. **Platt scaling** (Platt, 1999) fixes this by fitting a one-variable logistic "
        "regression that maps the model's raw score s to a probability:")
    R.equation("P(churn | s) = 1 / (1 + e^−(a·s + b))", "platt")
    R.p("To avoid bias, a and b are fitted on out-of-fold scores, that is, scores for customers the model did not see "
        "during training. Platt scaling is monotonic, so it does not change how customers are ranked. For probability "
        "scores we apply it to the log-odds of the raw probability, so a = 1 and b = 0 mean 'no change'.")
    R.p("Van Calster et al. (2019) call calibration the 'Achilles heel' of predictive analytics: a model can rank "
        "well and still give misleading probabilities, which matters whenever the probabilities feed a decision or a "
        "cost estimate. They recommend reporting calibration alongside discrimination. We report the **Brier score** "
        "(mean squared error of the probabilities), the **log loss**, the **expected calibration error** (ECE) over "
        "B = 10 bins of equal size, and the **calibration slope and intercept** (a logistic regression of the outcome "
        "on the logit of the predicted probability; slope 1 and intercept 0 are ideal):")
    R.equation("Brier = (1/n) Σ_i (p_i − y_i)²        ECE = Σ_b (n_b / n) · | ȳ_b − p̄_b |", "calib")

    R.h2("2.9 Explainable AI with SHAP")
    R.p("SHAP (SHapley Additive exPlanations) explains an individual prediction by dividing it fairly among the input "
        "attributes, using Shapley values from cooperative game theory (Lundberg & Lee, 2017). For a customer x the "
        "model output f(x) is written as:")
    R.equation("f(x) = φ₀ + Σ_j φ_j", "shap")
    R.p("where φ₀ is the average model output over a reference (background) set of customers and φ_j is the "
        "contribution of attribute j. A positive φ_j pushes this customer's risk up; a negative one pushes it down. "
        "Averaging |φ_j| over many customers gives a global importance ranking. Exact, fast algorithms exist for linear "
        "models and tree ensembles; a slower, model-agnostic Kernel SHAP covers other models. For a linear model with "
        "independent reference values, φ_j = β_j (x_j − x̄_j), so the training-set mean is an exact reference. When "
        "attributes are strongly correlated, the model can split their joint effect among them in many equivalent "
        "ways, so their individual SHAP values may offset each other. Because the values are additive, the sum over a "
        "group of related attributes is still an exact attribution for the group. SHAP describes what the __model__ "
        "relies on. It does not prove that an attribute __causes__ churn.")

    R.h2("2.10 Trends and Research Frontiers")
    R.p("Five current research directions shaped the design of this project and frame its future work.")
    R.p("**Tree ensembles versus deep learning on tabular data.** Grinsztajn, Oyallon and Varoquaux (2022) benchmark "
        "deep networks against tree-based models on 45 medium-sized tabular datasets and find that tree ensembles such "
        "as XGBoost and random forests remain the state of the art at that scale, partly because tabular targets are "
        "irregular and many attributes are uninformative. Our training set has a few thousand rows and 16 attributes, "
        "so we compare tree ensembles rather than deep networks.")
    R.p("**Tabular foundation models.** A newer direction pre-trains one model on millions of synthetic tables and "
        "then predicts a new small table without task-specific training. TabPFN (Hollmann et al., 2025) does this "
        "with a transformer and, in the authors' benchmarks on datasets of up to 10,000 rows, outperformed tuned "
        "gradient-boosting ensembles in a fraction of the time. Our data falls in that range, so TabPFN is a natural "
        "candidate for future work (Section 5.4).")
    R.p("**Interpretable models for high-stakes decisions.** Rudin (2019) argues that when an interpretable model "
        "performs as well as a black box, the interpretable model should be used, instead of explaining the black box "
        "afterwards. Our selection rule follows this idea: among variants within a small margin of the best score, it "
        "prefers the most interpretable one. Hybrid churn models such as the logit leaf model of De Caigny, Coussement "
        "and De Bock (2018), which fits a separate logistic regression in each leaf of a shallow tree, pursue the same "
        "goal.")
    R.p("**Calibration and probability quality.** As Section 2.8 explains, discrimination metrics alone do not show "
        "whether probabilities can be trusted (Van Calster et al., 2019). Reporting calibration metrics next to "
        "ROC-AUC is becoming standard practice in applied prediction.")
    R.p("**Profit-driven evaluation.** Verbeke et al. (2012) argue that churn models should be judged by the profit "
        "of the retention campaign they drive, and propose a maximum-profit criterion. Our precision floor is a "
        "simple stand-in for this idea. The demo goes one step further and estimates the expected net value of "
        "calling a customer with calibrated churn probability p:")
    R.equation("EV = p · s · (g · m · M − c_offer) − (1 − p) · a · c_offer − c_call", "ev")
    R.p("where s is the share of churners who are saved by the call, g the profit margin, m the extra months a saved "
        "customer stays, M the monthly bill, c_offer the cost of an accepted offer, a the share of loyal customers who "
        "take the offer anyway, and c_call the cost of the call. The equation is only as good as its assumptions, "
        "which the user sets; they are not results of this project.")

    R.h2("2.11 Related Work")
    R.p("Churn prediction has a long research record. {tab:related} summarises studies that are close to this "
        "project in data or method.")
    R.table("related", "Selected churn-prediction studies and what this project takes from them.",
            ["Study", "Data", "Methods", "Relevance to this project"],
            [["Lemmens & Croux (2006)", "US wireless carrier", "Bagging and boosting trees vs. logistic regression",
              "Tree ensembles can beat a single logistic model; we include RF and XGBoost"],
             ["Burez & Van den Poel (2009)", "Six real churn datasets",
              "Under-sampling, cost-sensitive learning, weighted random forests",
              "Imbalance needs explicit handling and suitable metrics; we compare three strategies"],
             ["Verbeke et al. (2012)", "Operator datasets from several countries",
              "Large benchmark of classifiers; maximum-profit criterion",
              "Model rankings depend on the metric; we use a budget-based main metric"],
             ["Vafeiadis et al. (2015)", "Public telecom churn data",
              "Neural networks, SVM, trees, naïve Bayes, logistic regression, with and without boosting",
              "Typical multi-model comparison; reports accuracy, which we avoid as main metric"],
             ["Coussement et al. (2017)", "Telecom operator",
              "Data-preparation methods for logistic regression",
              "Good preparation lets logistic regression compete with complex models"],
             ["De Caigny et al. (2018)", "Fourteen churn datasets",
              "Logit leaf model (tree segments + logistic regression)",
              "Interpretable hybrids can match ensembles; supports our interpretability tie-break"],
             ["Ahmad et al. (2019)", "SyriaTel operator, big-data platform",
              "Decision tree, random forest, GBM, XGBoost",
              "XGBoost performed best (AUC ≈ 0.93) with rich usage data we do not have"],
             ["Saleh & Saha (2023)", "Four datasets (three public, one Danish student survey)",
              "Random forest, AdaBoost, logistic regression, XGBoost, decision tree",
              "Recent comparison on similar tabular data"],
             ["Wagh et al. (2024)", "Telecom churn data", "Random forest, KNN, decision tree",
              "Recent comparison; scores not comparable across studies"]],
            widths_cm=[3.2, 3.2, 4.6, 5.0], font_size=8)
    R.p("Three patterns stand out. First, results differ widely between studies because datasets, preprocessing, "
        "validation and metrics differ, so published scores only frame expectations. Second, many applied studies "
        "report accuracy, which is misleading on imbalanced data (Section 2.7), and few evaluate a model under a "
        "budget constraint, as Verbeke et al. (2012) recommend. Third, interpretable models often come close to the "
        "best ensembles (Coussement et al., 2017; De Caigny et al., 2018). This project therefore judges every model "
        "against baselines trained on exactly the same data and folds, uses a budget-based main metric, reports "
        "calibration and subgroup results, and checks its model comparison with nested cross-validation.")


# ---------------------------------------------------------------------------
def _feature_rows(ctx):
    """One row per model attribute: type, values and number of encoded columns."""
    cats = ctx["churn_by_cat"]
    rows, total = [], 0
    for f in ctx["frozen"]["features"]:
        if f in ctx["numeric_ranges"]:
            lo, hi = ctx["numeric_ranges"][f]
            unit = (f"{lo:,.0f}–{hi:,.0f} months" if "Tenure" in f else f"${lo:,.0f}–${hi:,.0f}")
            rows.append([f, "Numeric", unit, "1 (standardised)"])
            total += 1
            continue
        levels = cats.loc[cats["feature"] == f, "category"].astype(str).tolist()
        n = 1 if len(levels) == 2 else len(levels)
        total += n
        kind = "Binary" if len(levels) == 2 else ("Ordinal (encoded as nominal)" if f == "Contract" else "Nominal")
        rows.append([f, kind, ", ".join(levels), str(n)])
    return rows, total


def chapter3(R, ctx, root, assets):
    R.set_chapter(3)
    R.h1("Chapter 3  Methods")
    R.h2("3.1 Overall Workflow")
    R.p("The project follows the five KDD stages. {fig:workflow} summarises what happens at each stage, and "
        "{tab:stages} maps the stages to the eight numbered scripts in the source code. Every script reads its inputs "
        "from and writes its outputs to fixed locations, so the whole pipeline can be rerun with one command "
        "(python scripts/run_all.py).")
    R.figure(assets / "kdd_workflow.png", "workflow", "The KDD workflow applied in this project.", width_cm=16)
    R.table("stages", "Pipeline stages, KDD mapping, inputs and outputs.",
            ["Script", "KDD stage", "Input", "Main output"],
            [["00_download_data.py", "Selection", "Kaggle link", "data/raw/Telco_customer_churn.xlsx"],
             ["01_explore_data.py", "Selection / Preprocessing", "Raw file", "Data-quality report, EDA figures"],
             ["02_baseline_and_freeze.py", "Preprocessing / Evaluation design", "Raw file",
              "Train/test split, baseline scores, frozen criteria (JSON)"],
             ["03_compare_models.py", "Transformation / Data Mining", "Training set, frozen criteria",
              "CV comparison of 17 variants, best settings"],
             ["04_select_and_test.py", "Evaluation", "CV results, test set",
              "Final calibrated model, test evaluation, subgroup tests"],
             ["05_explain_model.py", "Interpretation", "Final model", "SHAP tables and figures"],
             ["06_sensitive_feature_check.py", "Evaluation", "Final model settings",
              "Gender / Senior Citizen reverse ablation"],
             ["07_robustness_checks.py", "Evaluation", "Training set, CV results",
              "Nested CV, search-budget and attribute checks"],
             ["app/streamlit_app.py", "Interpretation (use)", "Final model", "Interactive demo"]],
            widths_cm=[4.6, 3.6, 3.2, 4.6], font_size=8.5)
    R.p(f"Shared code lives in the src/ package (data loading, features, models, metrics, selection rule, final model, "
        f"SHAP, scoring for the demo). {ctx['n_tests']} automated tests in tests/ check the data cleaning, the "
        "leakage-free pipeline, the metrics, the selection rule, the saved model, the demo's input checks and a small "
        "end-to-end run of the pipeline.")

    R.h2("3.2 Data Selection")
    R.p("**Source and provenance.** IBM published the Telco Customer Churn data as part of its Cognos Analytics sample "
        "data (Macko, 2019). We use the Excel file Telco_customer_churn.xlsx from the Kaggle dataset 'Telco customer "
        "churn: IBM dataset' (TanKY, 2020), which Kaggle describes as the IBM Cognos Analytics 11.1.3+ base sample. "
        "IBM describes the company as fictional, so the records are sample data, not real customers. Every count in "
        "this report was computed from the downloaded file, whose SHA-256 checksum is recorded in data/README.md.")
    R.p("**Licensing.** The IBM page shows a general IBM Community copyright notice and no dataset licence; the Kaggle "
        "page lists the licence as 'Other (specified in description)' but the description gives no terms. Because "
        "neither clearly allows redistribution, we use the data for academic study only, link to the Kaggle page and "
        "do not re-host the file. The repository includes a script that downloads it from the original source.")
    R.p(f"**Description.** The file has {ctx['rows']:,} rows and {ctx['cols']} columns; each row is one customer. "
        "{tab:columns} groups the columns and shows which ones are kept and which ones the model uses.")
    R.table("columns", "Column groups in the raw file and their use.",
            ["Group", "Columns", "Used by the model?", "Reason"],
            [["Identifiers and location", "CustomerID, Count, Country, State, City, Zip Code, Lat Long, Latitude, "
              "Longitude", "No (dropped)", "Identify a row or place; Country and State are constant"],
             ["Household", "Partner, Dependents", "Yes", "Customer situation"],
             ["Demographics", "Gender, Senior Citizen", "No (kept for the fairness check)",
              "Sensitive; no measurable benefit (Section 3.3)"],
             ["Services", "Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device "
              "Protection, Tech Support, Streaming TV, Streaming Movies", "Yes", "What the customer buys"],
             ["Account and billing", "Tenure Months, Contract, Paperless Billing, Payment Method, Total Charges",
              "Yes", "Relationship and billing behaviour"],
             ["Monthly bill", "Monthly Charges", "No (kept for EDA and the demo's bill estimate)",
              "Almost exactly the sum of the service prices (Section 3.3)"],
             ["Target", "Churn Label (Yes/No)", "Target", "What we predict"],
             ["Leakage", "Churn Value, Churn Score, CLTV, Churn Reason", "No (dropped)", "Derived from or only exist "
              "because of the outcome"]],
            widths_cm=[3.0, 6.0, 3.0, 4.0], font_size=8.5)
    R.p("**Target.** Churn Label is Yes when the customer left the company this quarter and No when they stayed. "
        f"The file has {ctx['churned']:,} churned customers ({ctx['churn_rate']:.1%}) and {ctx['stayed']:,} retained "
        f"customers ({1 - ctx['churn_rate']:.1%}).")
    R.p("**Leakage removal.** Four columns are removed because they reveal the answer: Churn Value duplicates the "
        "target, Churn Score is the output of an IBM predictive model, Churn Reason exists only for customers who "
        "left, and CLTV (customer lifetime value) is computed by IBM formulas that may encode churn. Identifier and "
        f"location columns are also dropped. This leaves {ctx['n_attributes']} customer attributes.")

    R.h2("3.3 Attribute Selection: 19 Attributes Kept, 16 Used by the Model")
    R.p(f"Of the {ctx['n_attributes']} attributes, three are kept in the data but not given to the classifier. "
        "This decision was made in version 2 of the pipeline (Section 3.13) from training-set evidence only.")
    R.bullets([
        "**Monthly Charges** is redundant. A linear regression of Monthly Charges on the nine service attributes "
        f"explains it almost completely on the training set (R² = {ctx['shap_coll']['r2_monthly_charges_from_services']:.4f}, "
        "residual SD about $1), so the bill is essentially the price list applied to the services. In version 1 "
        "the Logistic Regression gave Monthly Charges a large negative coefficient (−2.01 per SD) that the service "
        "coefficients cancelled out, which made both the coefficients and the SHAP values misleading. The fitted "
        "price list (phone $20, extra lines $5, DSL $25, fibre optic $50, each protection or support add-on $5, "
        "each streaming service $10) is kept so that the demo can estimate a customer's bill.",
        "**Gender and Senior Citizen** are sensitive demographic attributes. In the version 1 cross-validation, "
        f"removing both changed recall at the {ctx['floor']:.0%} precision floor by only −0.009 (0.528 to 0.519, "
        "while the fold-to-fold SD was 0.095) and left PR-AUC and ROC-AUC unchanged. Using them would add fairness "
        "risk without a measurable benefit. They are kept to check whether the model treats these groups "
        "differently (Section 3.10).",
    ])
    rows, n_enc = _feature_rows(ctx)
    R.p(f"{{tab:features}} lists the {ctx['n_features']} model attributes: {ctx['n_numeric']} numeric and "
        f"{ctx['n_categorical']} categorical. After encoding they become {n_enc} numeric columns. Stage 06 and "
        "stage 07 test the decision in both directions by adding Gender, Senior Citizen or Monthly Charges back "
        "(Sections 4.8 and 4.9).")
    R.table("features", "The attributes used by the model and their encoding.",
            ["Attribute", "Type", "Values", "Encoded columns"],
            rows + [["Total", "", f"{ctx['n_features']} attributes", str(n_enc)]],
            widths_cm=[3.4, 3.4, 7.0, 2.2], font_size=8, bold_rows=(len(rows),))

    R.h2("3.4 Data Preprocessing")
    R.p("The exploration script (stage 01) profiles every column. {tab:quality} lists what it found and how each issue "
        "was handled.")
    R.table("quality", "Data-quality checks and handling.",
            ["Check", "Finding", "Handling"],
            [["Missing values", f"Total Charges is blank for {ctx['blank_total']} customers; all have tenure 0",
              "Set to 0: they have not been billed yet. A fixed per-row rule, so it is safe before the split"],
             ["Data types", "Total Charges stored as text", "Converted to numeric"],
             ["Text formatting", "Possible leading/trailing spaces", "Stripped from all text values"],
             ["Validation", "Unexpected categories or impossible numbers would break the pipeline",
              "The loader stops with a clear error if a category, a range or a column is unexpected"],
             ["Duplicates", f"No duplicate customer IDs; {ctx['dup_rows']} rows share identical model attributes",
              "Kept: identical plans are plausible for different customers"],
             ["Churn Reason", f"Empty for all {ctx['stayed']:,} retained customers", "Not used (leakage); shown "
              "in EDA only as context"],
             ["Outliers", "Tenure 0–72 months, monthly charges $18–$119, no impossible values", "No removal needed"],
             ["Redundancy", f"Total Charges correlates with tenure (r = {ctx['corr_tt']:.2f}); the services explain "
              f"Monthly Charges almost fully (R² = {ctx['shap_coll']['r2_monthly_charges_from_services']:.4f})",
              "Monthly Charges not used by the model (Section 3.3); tenure and Total Charges kept and explained "
              "together as one SHAP group"]],
            widths_cm=[3.0, 6.5, 6.5], font_size=8.5)
    R.p("**Train–test split.** Before any data-dependent transformation, the data is split once into a training set "
        f"({ctx['train_n']:,} customers) and a test set ({ctx['test_n']:,} customers) with stratification, so both keep "
        f"the {ctx['churn_rate']:.1%} churn rate. The row indices are saved so every stage and every team member uses "
        "the same split. Only stage 04 reads the test set (Section 4.6).")

    R.h2("3.5 Data Transformation")
    R.p("Transformation happens inside every model pipeline, in this order:")
    R.bullets([
        f"**Scale:** the {ctx['n_numeric']} numeric attributes (Tenure Months, Total Charges) are standardised "
        "({eq:zscore}); the categorical attributes pass through unchanged.",
        "**Oversample (SMOTE-NC variants only):** SMOTE-NC creates synthetic churners from the scaled numeric and "
        "the original categorical attributes, so that every attribute counts on the same scale when neighbours "
        "are found and categories are copied, not averaged.",
        f"**Encode:** the {ctx['n_categorical']} categorical attributes are one-hot encoded (one column for Yes/No "
        f"attributes, one column per level otherwise), giving {n_enc} numeric columns in total.",
        "**Classify:** the classifier is trained on the encoded matrix.",
    ])
    R.p("Because the whole pipeline is refitted inside each cross-validation fold, the scaler, the oversampler and the "
        "encoder only ever learn from training-fold rows, and validation rows are never resampled. This is the "
        "leakage-free design required by objective O1. Automated tests check that the numeric attributes are scaled "
        "before SMOTE-NC and that every model variant and both baselines use the same preprocessing.")

    R.h2("3.6 Validation Design")
    R.bullets([
        f"**Hold-out test set:** stratified 80/20 split, seed {ctx['seed']}; used only by stage 04.",
        f"**Cross-validation:** stratified {ctx['folds']}-fold CV on the training set with one fixed seed. Every model "
        "variant and both baselines are tuned and scored on exactly the same five folds, so paired fold-by-fold "
        "comparisons are possible.",
        "**Tuning:** random search whose number of candidates grows with the size of the search space "
        f"({{tab:search}}); the setting with the best mean main metric is kept.",
        "**Reporting:** mean and standard deviation of every metric across the five folds.",
        "**Robustness (stage 07):** nested cross-validation and further checks on the training set only "
        "(Section 3.11).",
    ])

    R.h2("3.7 Imbalance Strategies and Models")
    R.p("Each of the six classifiers is combined with each imbalance strategy: the original data, SMOTE-NC, and class "
        "weights ('balanced' weights; scale_pos_weight = "
        f"{ctx['spw']:.2f} for XGBoost). KNN has no class-weight option, so the comparison has 6 × 3 − 1 = "
        "**17 variants**, plus the two baselines. {tab:search} lists the hyperparameters searched for each model and "
        "the number of random candidates per variant.")
    it = ctx["n_iter"]
    R.table("search", "Hyperparameter search spaces and random-search budget per variant.",
            ["Model", "Fixed settings", "Searched hyperparameters", "Candidates"],
            [["Logistic Regression", "liblinear solver", "C ~ log-uniform(0.001, 100); penalty ∈ {L1, L2}",
              str(it["Logistic Regression"])],
             ["Decision Tree", "CART", "max_depth ∈ {3,4,5,6,8,10,12, none}; min_samples_leaf 1–99; criterion ∈ "
              "{gini, entropy}", str(it["Decision Tree"])],
             ["Random Forest", "300 trees", "max_depth ∈ {4,6,8,10,14, none}; min_samples_leaf 1–29; max_features ∈ "
              "{sqrt, 0.3, 0.5}", str(it["Random Forest"])],
             ["SVM", "RBF kernel", "C ~ log-uniform(0.01, 100); γ ~ log-uniform(0.001, 1)", str(it["SVM"])],
             ["KNN", "—", "k 5–150; weights ∈ {uniform, distance}; p ∈ {1, 2}", str(it["KNN"])],
             ["XGBoost", "hist trees, log-loss", "trees 100–599; learning rate ~ log-uniform(0.01, 0.3); depth 2–6; "
              "min_child_weight 1–9; subsample 0.6–1.0; colsample 0.5–1.0; λ ~ log-uniform(0.1, 10)",
              str(it["XGBoost"])]],
            widths_cm=[3.0, 2.6, 8.6, 1.8], font_size=8.5)
    R.p(f"In total the search fits {ctx['n_fits']:,} models (candidates × 5 folds, summed over the 17 variants). "
        "Version 1 gave every model 20 candidates; the larger budgets for the tree ensembles respond to a version 1 "
        "check in which a 60-candidate search improved them (Section 3.13).")

    R.h2("3.8 Evaluation Metrics and Frozen Success Criteria")
    R.p(f"**Main metric.** Recall at a {ctx['floor']:.0%} precision floor (Section 2.7). The floor means that at most 3 of "
        "every 10 customers the team contacts would have stayed anyway. It stands in for the retention budget, since "
        "we do not model money directly.")
    R.p("**Supporting metrics.** PR-AUC, ROC-AUC, and precision, recall and F1 at each model's default decision rule "
        "(probability 0.5, or SVM margin 0).")
    R.p("**Freezing the criteria.** To avoid moving the goalposts after seeing results, stage 02 runs only the two "
        "baselines, checks that the floor is reachable on Logistic Regression's out-of-fold predictions, and then "
        "writes the values in {tab:frozen} to reports/frozen_criteria.json before any other model is trained. "
        "Version 2 re-froze them in the same way before re-tuning (Section 3.13).")
    R.table("frozen", "Criteria frozen after the baseline run and before tuning.",
            ["Item", "Frozen value", "How it was set"],
            [["Precision floor", f"{ctx['floor']:.0%}", "Working assumption from the proposal; reachable on the "
              f"benchmark (recall {ctx['lr_oof']:.1%} out-of-fold)"],
             ["Minimum improvement margin", f"{ctx['margin']:.3f} ({ctx['margin'] * 100:.0f} recall points)",
              "Fixed: the smallest gain the retention team would notice"],
             ["Success threshold", f"{ctx['success_threshold']:.3f}", "Benchmark CV mean "
              f"({ctx['lr_cv']:.3f}) + margin"],
             ["ROC-AUC target", f"≥ {ctx['roc_target']:.3f}", "Benchmark CV mean"],
             ["PR-AUC target", f"≥ {ctx['pr_target']:.3f}", "Benchmark CV mean"],
             ["Selection rule", "See text", "AUC targets as a filter, then the highest CV main metric; near-ties "
              "broken by interpretability"]],
            widths_cm=[4.0, 4.2, 7.8], font_size=8.5)
    R.p("**Selection rule** (implemented in src/selection.py and tested):")
    R.bullets([
        "Keep the variants whose CV mean ROC-AUC and PR-AUC reach the frozen targets (compared at three decimals).",
        "Rank them by mean CV recall at the floor.",
        "Treat every variant within the frozen margin of the top score as tied, and choose the easiest to explain, "
        "in the order Logistic Regression, Decision Tree, Random Forest, XGBoost, KNN, SVM.",
        "If no variant reaches both targets, apply the same steps to all variants and report that the targets were "
        "missed.",
    ])
    R.p("This puts the proposal's rule into practice: choose the final model on performance, improvement over the "
        "baselines and ease of explanation (Rudin, 2019).")
    R.p("**Success criteria.** (1) The best model beats the dummy baseline and Logistic Regression on recall at the "
        "floor; (2) the gain over Logistic Regression exceeds the frozen margin and the fold-to-fold SD; (3) the "
        "selected model meets the ROC-AUC and PR-AUC targets; (4) test results are reported with bootstrap 95% "
        "confidence intervals; (5) SHAP identifies the attributes that drive predictions; (6) the demo runs without "
        "errors and shows a calibrated risk score with its main factors.")

    R.h2("3.9 Final Model, Calibration and Test Evaluation")
    R.p("The selected variant is refitted on the whole training set. Its out-of-fold training scores (from the same "
        "five folds) are used to fit a Platt calibrator ({eq:platt}), which turns raw scores into realistic "
        "probabilities. Two thresholds on the calibrated probability are then frozen, still without touching the "
        "test set:")
    R.bullets([
        f"**High risk (call list):** the probability at which out-of-fold precision reaches the {ctx['floor']:.0%} "
        "floor. If several thresholds give the same highest recall, the highest of them is used, so no customer is "
        "flagged without catching an extra churner.",
        f"**Medium risk (watch list):** the average churn rate ({ctx['churn_rate']:.1%}); customers above it are "
        "riskier than average.",
        "**Low risk:** everyone else.",
    ])
    R.p("The calibrated model then scores the test set (once in each pipeline version; Section 3.13 explains why "
        "there were two). We report the main and supporting metrics; the "
        "confusion matrix at the high-risk threshold; 95% bootstrap confidence intervals from "
        f"{ctx['n_boot']:,} resamples of the test customers (drawn without stratification so that the churn rate "
        "varies as it would in a new sample; resamples with only one class are skipped); a one-sided Hanley–McNeil "
        "test of the test ROC-AUC against the frozen target ({eq:hanley}); the calibration metrics of {eq:calib}; "
        "cumulative gains; the risk tiers; and an analysis of the missed churners and wasted offers.")

    R.h2("3.10 Interpretation and Fairness Check")
    R.p("The final model is explained with the SHAP explainer that suits its family: Linear SHAP for Logistic "
        "Regression, with the training-set mean as the reference, which is exact for a linear model (Section 2.9); "
        "Tree SHAP with 500 training customers as the reference for tree models; and Kernel SHAP with 20 k-means "
        "centres otherwise. SHAP values of the one-hot columns of one attribute are summed, which is exact because "
        "SHAP values are additive, so each business attribute gets one contribution. Related attributes are then "
        "summed into six attribute groups: Contract; Tenure and Total Charges; Services; Payment method; Paperless "
        "billing; and Partner and dependents. Tenure and Total Charges are grouped because they are strongly "
        f"correlated (r = {ctx['corr_tt']:.2f}), so the model cannot separate their effects. Global importance is "
        "computed on the test set, and the direction of each group's effect is shown as its average SHAP value per "
        "customer segment. Local explanations are shown for two hypothetical customers rather than real rows, in line "
        "with the decision not to publish row-level data.")
    R.p("Although the model does not use Gender or Senior Citizen, it can still treat these groups differently "
        "through related attributes: in the data, senior customers pay by electronic check more often (52% against "
        "30%) and more often have fibre-optic internet (73% against 38%), both of which go with higher churn. Two "
        "checks address RQ4:")
    R.bullets([
        "**Subgroup results on the test set (stage 04):** flag rate, precision and recall at the high-risk threshold "
        "and ROC-AUC per group, with bootstrap confidence intervals, and a two-proportion z-test ({eq:ztest}) for "
        "each difference in flag rate, precision and recall.",
        "**Reverse ablation on the training set (stage 06):** the selected variant is re-run with the same settings "
        "and folds with Gender added, Senior Citizen added, and both added. If adding them barely changes the main "
        "metric, leaving them out costs nothing.",
    ])
    R.p("These checks inform recommendations only; they do not change the final model.")

    R.h2("3.11 Robustness Checks")
    R.p("Stage 07 asks whether the model comparison of stage 03 holds up. It reads only the training set and does not "
        "change the selection, the final model or its test result.")
    R.bullets([
        "**Nested cross-validation (Cawley & Talbot, 2010).** Each of the five outer folds is held out completely. "
        "For each model, an inner 3-fold search on the other four folds tunes all of its imbalance strategies with "
        "12 random candidates each and keeps the best strategy and settings, which are then scored on the held-out "
        "fold. The gap between the stage 03 score and the nested score measures the optimism of tuning and scoring "
        "on the same folds. In each outer fold the frozen selection rule is also applied to the inner scores, which "
        "audits the whole selection procedure, not just one model.",
        "**Search budget.** Three variants are re-tuned with 60 candidates on the stage 03 folds to test whether a "
        "model lost only for lack of tuning.",
        "**Attribute checks.** The selected variant is re-tuned with Monthly Charges added back and without Total "
        "Charges (and, if Logistic Regression is selected, with an L2 penalty only), and compared fold by fold with "
        "the selected model.",
    ])

    R.h2("3.12 Demo Application")
    R.p("The Streamlit demo loads the saved final model. A user can describe one customer with dropdowns and sliders "
        "that cannot create impossible combinations (for example, streaming without internet), or upload a CSV or "
        "Excel file of customers, which is checked column by column with clear messages about the rows to fix. For "
        "each customer the app shows the calibrated churn probability, the risk tier, the attribute groups that push "
        "the risk up or down (SHAP), and suggested actions for High and Medium risk customers only. The monthly bill "
        "is estimated from the fitted price list when it is not given. A value panel applies {eq:ev} with six "
        "assumptions that the user can change, and compares four ways of choosing whom to call.")

    R.h2("3.13 Revisions Between Version 1 and Version 2")
    R.p(f"The pipeline was run twice. Version 1 (4–5 December) selected {V1['variant']} with a CV recall at the floor "
        f"of {V1['cv_recall']:.3f} ± {V1['cv_std']:.3f}, and its single test evaluation gave a recall at the floor of "
        f"{V1['test_recall']:.3f} and a ROC-AUC of {V1['test_roc']:.3f}. A code review on 11 December found three bugs "
        "that affect every model and several design choices worth changing. Stages 02 to 07 were therefore re-run "
        "from scratch with the same split and seed (version 2). {tab:revisions} lists the changes; each is recorded "
        "in the decision log.")
    R.table("revisions", "Changes between version 1 and version 2 of the pipeline.",
            ["Item", "Version 1", "Version 2", "Reason"],
            [["SMOTE-NC input", "Unscaled numeric attributes", "Scaled first (scale → SMOTE-NC → encode)",
              "Bug: Total Charges (SD ≈ $2,280) dominated the neighbour distance"],
             ["High-risk threshold ties", "Lowest of tied thresholds", "Highest of tied thresholds",
              "Bug: flagged extra customers without catching extra churners"],
             ["AUC targets", "Frozen but not applied", "Applied as an eligibility filter", "Bug: rule did not "
              "match the frozen design"],
             ["Model attributes", f"{V1['n_features']} ({V1['n_encoded']} encoded columns)",
              f"{ctx['n_features']} ({n_enc} encoded columns)", "Redundant Monthly Charges; sensitive attributes "
              "without measurable benefit (Section 3.3)"],
             ["Improvement margin", f"max(0.02, fold SD) = {V1['margin']:.3f}", f"Fixed {ctx['margin']:.2f}",
              "The fold SD made almost every variant a tie; paired differences and nested CV now handle noise"],
             ["Search budget", "20 candidates for every model", "20–40, growing with the search space",
              "A 60-candidate check improved the tree ensembles"],
             ["Test statistics", "Stratified bootstrap", "Unstratified bootstrap; calibration metrics; "
              "Hanley–McNeil test; subgroup CIs and z-tests; error analysis",
              "Honest uncertainty; fairness needs significance tests"],
             ["SHAP", "100 reference rows; 8 groups", "Training mean (LR) or 500 rows; 6 groups",
              "Exact reference for linear models; fewer, cleaner groups"],
             ["Nested CV", "Strategy fixed from stage 03", "Strategy chosen inside the inner loop",
              "The fixed strategy leaked outer-fold information"],
             ["Demo", "Demographic inputs; 3 value assumptions", "No demographic inputs; 6 value assumptions; "
              "no call for Low risk", "Matches the model; counts wasted offers and profit margin"]],
            widths_cm=[2.8, 3.6, 4.4, 5.2], font_size=8)
    R.p("**Honesty note.** The version 1 test set had already been used once, and version 2 evaluates the same test "
        "set a second time. Keeping the split was deliberate: a new split would have mixed the two versions' "
        "differences with sampling noise. Every version 2 change is justified by training-set evidence or by a code "
        "bug, never by the version 1 test result, and Chapter 4 reports both results. Even so, the version 2 test "
        "figures are slightly less 'untouched' than a first look would be, and should be read with that in mind.")

    R.h2("3.14 Tools and Reproducibility")
    R.p("The project is written in Python 3.10 with pandas, scikit-learn 1.7 (Pedregosa et al., 2011), "
        "imbalanced-learn 0.14 (Lemaître et al., 2017), XGBoost 3.2, SHAP 0.49, matplotlib and Streamlit 1.65 "
        "(exact versions in requirements-lock.txt). A single random seed "
        f"({ctx['seed']}) controls the split, the folds, the samplers and the models. The split indices, frozen "
        "criteria, best hyperparameters and final model are saved to disk; stages 03 and 07 cache every finished "
        "unit so that an interrupted run resumes; and scripts/run_all.py reruns every stage in order. Because the "
        "experiment laptop had little memory, all searches ran single-threaded; a full run takes about "
        f"{ctx['runtime_text']}.")
