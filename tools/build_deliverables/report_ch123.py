"""Cover page and Chapters 1-3 of the final report (text that does not depend on results)."""
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm

TITLE = "Telecom Customer Churn Classification Using the IBM Telco Customer Churn Dataset for Retention Support"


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
        "left from customers who stayed, and by turning those patterns into a churn risk score for every customer.")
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
    R.p("This leads to three research questions:")
    R.bullets([
        "**RQ1.** Which of six classification models, combined with three ways of handling class imbalance, "
        f"identifies the most churners while keeping precision at or above {ctx['floor']:.0%}?",
        "**RQ2.** Does the best model beat simple baselines (a random dummy model and a plain Logistic Regression) "
        "by more than the natural variation between cross-validation folds?",
        "**RQ3.** Which customer attributes drive the predicted churn risk, and how can the retention team act on them?",
    ])
    R.h2("1.3 Objectives")
    R.p("Each objective is written so that it can be checked as met or not met at the end of the project, and is "
        "linked to a stage of the Knowledge Discovery in Databases (KDD) process (Fayyad et al., 1996).")
    R.table("objectives", "Project objectives, KDD stages and how each is checked.",
            ["ID", "Objective", "KDD stage", "Check"],
            [["O1", "Build one reproducible, leakage-free preprocessing pipeline (cleaning, encoding, scaling, "
                    "resampling) fitted on training data only.", "Selection, Preprocessing, Transformation",
              "Pipeline code runs end to end; split happens first; resampling only inside training folds."],
             ["O2", "Train and tune six classifiers under three imbalance strategies plus a dummy baseline, "
                    "with identical splits and metrics.", "Data Mining",
              "One table reports recall at the precision floor, PR-AUC, ROC-AUC, precision, recall and F1 "
              "(mean and SD over five folds) for every variant."],
             ["O3", "Show whether the best model beats the dummy baseline and Logistic Regression on the main "
                    "metric by more than the frozen margin.", "Evaluation",
              "Gain over Logistic Regression compared with the frozen margin and fold-to-fold SD."],
             ["O4", "Explain the final model with SHAP and present it in a Streamlit demo.", "Interpretation",
              "SHAP global and local explanations; demo runs without errors and shows risk and top factors."]],
            widths_cm=[1.0, 6.4, 3.4, 5.2], font_size=9)
    R.h2("1.4 Scope and Limitations")
    R.p("**In scope:** data preparation, model training and comparison, evaluation on a held-out test set, "
        "explanation of the chosen model, and a prototype demo application.")
    R.p("**Out of scope:** live deployment, real retention campaigns, monetary cost-benefit modelling (the precision "
        "floor stands in for the retention budget), time-based churn analysis (the data has no time dimension) and "
        "external datasets.")
    R.p("The dataset describes a fictional company, covers one region and one quarter, and was taken after some "
        "customers had already left. Our models therefore classify customers within this snapshot; they are not a "
        "forecast of a future quarter. These limits are discussed again in Chapter 5.")
    R.h2("1.5 Report Organisation")
    R.p("Chapter 2 explains the concepts and models used. Chapter 3 describes the data, the preprocessing steps, the "
        "validation design and the evaluation rules that were frozen before tuning. Chapter 4 explains the "
        "implementation and compares all models, then reports the single test-set evaluation, the SHAP "
        "explanations and the demo. Chapter 5 summarises the findings and gives recommendations. Chapter 6 (Appendix) "
        "contains the public links to the slides, dataset and source code, together with run instructions.")


# ---------------------------------------------------------------------------
def chapter2(R, ctx):
    R.set_chapter(2)
    R.h1("Chapter 2  Theoretical Basis")
    R.h2("2.1 Knowledge Discovery in Databases (KDD)")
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
        "This project follows these stages in order; Chapter 3 maps each stage to a script in the source code.")

    R.h2("2.2 Data Preprocessing and Transformation")
    R.p("Real data usually contains missing values, inconsistent formats and attributes measured on different scales "
        "(Han, Kamber & Pei, 2011). Three preprocessing ideas are central to this project.")
    R.p("**One-hot encoding.** Most classifiers need numeric input. A categorical attribute with k levels, such as "
        "Contract (month-to-month, one year, two year), is replaced by k binary indicator columns. Yes/No attributes "
        "need only one indicator column.")
    R.p("**Standardisation.** Distance-based models (KNN, SVM) and regularised linear models are sensitive to the scale "
        "of each attribute. Standardisation rescales a numeric attribute x to mean 0 and standard deviation 1:")
    R.equation("z = (x − μ) / σ")
    R.p("where μ and σ are estimated from the training data only.")
    R.p("**Data leakage.** Leakage happens when information that would not be available at prediction time reaches the "
        "model during training. It produces optimistic results that do not hold in practice. Two forms matter here: "
        "__target leakage__, where a predictor is derived from the outcome (for example a churn reason that only exists "
        "for customers who left), and __train–test contamination__, where statistics such as scaling parameters or "
        "synthetic samples are computed using validation or test rows. Wrapping every data-dependent step inside one "
        "pipeline that is refitted on each training fold prevents the second form (Scikit-learn developers, n.d.).")

    R.h2("2.3 Class Imbalance")
    R.p(f"In this dataset only {ctx['churn_rate']:.1%} of customers churned. When one class is much smaller, a classifier "
        "can reach high accuracy by mostly predicting the majority class while missing the cases that matter. Three "
        "common responses are compared in this project.")
    R.p("**Training on the original distribution** keeps the data as it is and relies on choosing a good decision "
        "threshold later. It is the reference point.")
    R.p("**SMOTE (Synthetic Minority Over-sampling Technique)** creates new minority examples by interpolating "
        "between a minority example x and one of its k nearest minority neighbours x̂ (Chawla et al., 2002):")
    R.equation("x_new = x + λ · (x̂ − x),   λ ~ Uniform(0, 1)")
    R.p("Standard SMOTE assumes all attributes are continuous. Our data is mostly categorical, so we use "
        "**SMOTE-NC** (nominal and continuous), described in the same paper: continuous attributes are interpolated "
        "as above, while each categorical attribute of the synthetic example takes the value that occurs most often "
        "among the k nearest neighbours. SMOTE balances the training data but can create unrealistic examples and "
        "distorts predicted probabilities, so it must only be applied to training folds.")
    R.p("**Class weighting** keeps the data unchanged but increases the penalty for misclassifying the minority "
        "class. With 'balanced' weights each class c receives weight w_c = n / (K · n_c), where n is the number of "
        "examples, K the number of classes and n_c the size of class c. XGBoost uses the equivalent parameter "
        "scale_pos_weight = n_negative / n_positive.")

    R.h2("2.4 Classification Models")
    R.p("Classification learns a function that assigns a class label (here: churn or stay) to a record described by "
        "attributes. We compare six models from four families so that the comparison covers different assumptions "
        "about how attributes relate to churn.")
    R.h3("2.4.1 Logistic Regression (linear)")
    R.p("Logistic Regression models the log-odds of churn as a linear combination of the attributes and maps it to a "
        "probability with the logistic (sigmoid) function:")
    R.equation("P(churn | x) = 1 / (1 + e^−(β₀ + β₁x₁ + … + β_px_p))")
    R.p("The coefficients β are estimated by maximising the (penalised) likelihood. An L2 penalty shrinks all "
        "coefficients; an L1 penalty can set some to exactly zero. The strength is controlled by C (smaller C means "
        "a stronger penalty). Each coefficient has a direct interpretation as a change in log-odds, which makes the "
        "model easy to explain (Hosmer, Lemeshow & Sturdivant, 2013). Its weakness is that it cannot capture "
        "interactions or non-linear effects unless they are added by hand.")
    R.h3("2.4.2 Decision Tree (tree-based)")
    R.p("A decision tree (CART) splits the data recursively on the attribute and threshold that make the resulting "
        "groups as pure as possible. Purity is measured with Gini impurity or entropy:")
    R.equation("Gini = 1 − Σ_k p_k²        Entropy = − Σ_k p_k · log₂ p_k")
    R.p("where p_k is the share of class k in a node. Trees are easy to read and capture interactions, but a deep tree "
        "overfits; maximum depth and minimum samples per leaf limit its growth (Breiman et al., 1984).")
    R.h3("2.4.3 Random Forest (bagging ensemble)")
    R.p("A random forest trains many decision trees, each on a bootstrap sample of the data and with a random subset "
        "of attributes considered at each split, and averages their votes (Breiman, 2001). Averaging many "
        "decorrelated trees reduces variance, so a forest usually generalises much better than a single tree, at the "
        "cost of interpretability.")
    R.h3("2.4.4 Support Vector Machine (kernel / distance-based)")
    R.p("A support vector machine finds the hyperplane that separates the classes with the largest margin, allowing "
        "some violations controlled by the penalty C (Cortes & Vapnik, 1995). With the radial basis function (RBF) "
        "kernel it can separate classes with curved boundaries:")
    R.equation("K(x, x′) = exp(−γ · ‖x − x′‖²)")
    R.p("The SVM output is a signed distance from the boundary (a margin score), not a probability; a calibration step "
        "is needed if probabilities are required.")
    R.h3("2.4.5 K-Nearest Neighbours (instance-based)")
    R.p("KNN stores the training data and classifies a new customer by the majority class among its k closest "
        "training customers, optionally weighting closer neighbours more (Cover & Hart, 1967). Distances use the "
        "Minkowski metric with p = 1 (Manhattan) or p = 2 (Euclidean). KNN needs scaled inputs and becomes slow to "
        "predict on large datasets because every prediction searches the training data.")
    R.h3("2.4.6 XGBoost (boosting ensemble)")
    R.p("Gradient boosting builds trees one after another, each new tree correcting the errors of the current "
        "ensemble. XGBoost (Chen & Guestrin, 2016) adds regularisation to the objective it minimises:")
    R.equation("Obj = Σ_i l(y_i, ŷ_i) + Σ_t Ω(f_t),     Ω(f) = γT + ½ λ ‖w‖²")
    R.p("where l is the log-loss, T is the number of leaves of a tree and w its leaf weights. Learning rate, tree depth, "
        "subsampling and the regularisation terms control overfitting. Boosted trees are often among the strongest "
        "models on tabular data, but they are harder to explain without tools such as SHAP.")
    R.h3("2.4.7 Baselines")
    R.p("A model is only useful if it beats simple alternatives. The **dummy (stratified) classifier** predicts churn "
        f"at random with the training churn rate ({ctx['churn_rate']:.1%}); it represents having no model at all. "
        "**Plain Logistic Regression** with default settings and no imbalance handling is the simple benchmark that "
        "more complex models must beat by a meaningful margin.")

    R.h2("2.5 Model Validation and Hyperparameter Tuning")
    R.p("A model must be judged on data it was not trained on. We hold out a stratified test set that is used only "
        "once, at the very end. Within the training set we use **stratified k-fold cross-validation** (Kohavi, 1995): "
        "the data is split into k folds with the same churn rate; each fold is used once for validation while the "
        "model is trained on the other k − 1 folds. The mean of the k scores estimates performance and their standard "
        "deviation shows how stable it is.")
    R.p("Hyperparameters (settings such as tree depth or C) are chosen with **random search** (Bergstra & Bengio, 2012): "
        "a fixed number of candidate settings is sampled from a defined search space and each is scored with "
        "cross-validation. Random search explores large spaces more efficiently than an exhaustive grid.")

    R.h2("2.6 Evaluation Metrics")
    R.p("For a churn model the positive class is 'churn'. The confusion matrix counts true positives (TP, churners "
        "flagged), false positives (FP, stayers flagged), false negatives (FN, churners missed) and true negatives "
        "(TN). From these:")
    R.equation("Precision = TP / (TP + FP)       Recall = TP / (TP + FN)       F1 = 2 · P · R / (P + R)")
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
        "contacted. **Bootstrap confidence intervals** (Efron & Tibshirani, 1993) quantify uncertainty in test "
        "metrics by recomputing them on many resamples of the test set.")

    R.h2("2.7 Probability Calibration")
    R.p("A model is calibrated when, among customers given a 30% churn probability, about 30% actually churn. "
        "Oversampling and class weights deliberately shift a model's scores upwards, and SVM scores are not "
        "probabilities at all. **Platt scaling** (Platt, 1999) fixes this by fitting a one-variable logistic "
        "regression that maps the model's raw score s to a probability:")
    R.equation("P(churn | s) = 1 / (1 + e^−(a·s + b))")
    R.p("To avoid bias, a and b are fitted on out-of-fold scores, that is, scores for customers the model did not see "
        "during training. Platt scaling is monotonic, so it does not change how customers are ranked.")

    R.h2("2.8 Explainable AI with SHAP")
    R.p("SHAP (SHapley Additive exPlanations) explains an individual prediction by dividing it fairly among the input "
        "attributes, using Shapley values from cooperative game theory (Lundberg & Lee, 2017). For a customer x the "
        "model output f(x) is written as:")
    R.equation("f(x) = φ₀ + Σ_j φ_j")
    R.p("where φ₀ is the average model output and φ_j is the contribution of attribute j. A positive φ_j pushes this "
        "customer's risk up; a negative one pushes it down. Averaging |φ_j| over many customers gives a global "
        "importance ranking. Exact, fast algorithms exist for linear models and tree ensembles; a slower, model-agnostic "
        "Kernel SHAP covers other models. When attributes are strongly correlated, the model can split their joint "
        "effect among them in many equivalent ways, so their individual SHAP values may offset each other. Because "
        "the values are additive, the sum over a group of related attributes is still an exact attribution for the "
        "group. SHAP describes what the __model__ relies on. It does not prove that an attribute __causes__ churn.")

    R.h2("2.9 Related Work")
    R.p("Applied studies of telecom churn typically compare several classifiers. Saleh and Saha (2023) compare random "
        "forest, AdaBoost, logistic regression, XGBoost and decision trees on four churn datasets, and Wagh et al. (2024) "
        "compare random forest, k-nearest neighbours and decision trees. Reported scores differ widely between studies because "
        "datasets, preprocessing, validation and metrics differ, and many studies report accuracy, which is misleading "
        "on imbalanced data. We therefore use published results only to frame expectations, and judge our models "
        "against baselines trained on exactly the same data and folds.")


# ---------------------------------------------------------------------------
def chapter3(R, ctx, root, assets):
    R.set_chapter(3)
    R.h1("Chapter 3  Methods")
    R.h2("3.1 Overall Workflow")
    R.p(f"{''}The project follows the five KDD stages. Figure 3.1 summarises what happens at each stage, and "
        "Table 3.1 maps the stages to the scripts in the source code. Every script reads its inputs from and writes "
        "its outputs to fixed locations, so the whole pipeline can be rerun with one command.")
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
              "Final calibrated model, single test evaluation"],
             ["05_explain_model.py", "Interpretation", "Final model", "SHAP tables and figures"],
             ["06_sensitive_feature_check.py", "Evaluation", "Final model settings", "Gender / Senior Citizen check"],
             ["app/streamlit_app.py", "Interpretation (use)", "Final model", "Interactive demo"]],
            widths_cm=[4.6, 3.6, 3.2, 4.6], font_size=8.5)

    R.h2("3.2 Data Selection")
    R.p("**Source and provenance.** IBM published the Telco Customer Churn data as part of its Cognos Analytics sample "
        "data (Macko, 2019). We use the Excel file Telco_customer_churn.xlsx from the Kaggle dataset 'Telco customer "
        "churn: IBM dataset' (TanKY, 2020), which Kaggle describes as the IBM Cognos Analytics 11.1.3+ base sample. "
        "IBM describes the company as fictional, so the records are sample data, not real customers. Every count in "
        "this report was computed from the downloaded file.")
    R.p("**Licensing.** The IBM page shows a general IBM Community copyright notice and no dataset licence; the Kaggle "
        "page lists the licence as 'Other (specified in description)' but the description gives no terms. Because "
        "neither clearly allows redistribution, we use the data for academic study only, link to the Kaggle page and "
        "do not re-host the file. The repository includes a script that downloads it from the original source.")
    R.p(f"**Description.** The file has {ctx['rows']:,} rows and {ctx['cols']} columns; each row is one customer. "
        "Table 3.2 groups the columns and shows which ones are used as predictors.")
    R.table("columns", "Column groups in the raw file and their use.",
            ["Group", "Columns", "Used?", "Reason"],
            [["Identifiers and location", "CustomerID, Count, Country, State, City, Zip Code, Lat Long, Latitude, "
              "Longitude", "No", "Identify a row or place; Country and State are constant"],
             ["Demographics", "Gender, Senior Citizen, Partner, Dependents", "Yes", "Customer profile (sensitivity "
              "checked in 4.8)"],
             ["Services", "Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device "
              "Protection, Tech Support, Streaming TV, Streaming Movies", "Yes", "What the customer buys"],
             ["Account and billing", "Tenure Months, Contract, Paperless Billing, Payment Method, Monthly Charges, "
              "Total Charges", "Yes", "Relationship and billing behaviour"],
             ["Target", "Churn Label (Yes/No)", "Target", "What we predict"],
             ["Leakage", "Churn Value, Churn Score, CLTV, Churn Reason", "No", "Derived from or only exist because "
              "of the outcome"]],
            widths_cm=[3.3, 6.6, 1.4, 4.7], font_size=8.5)
    R.p("**Target.** Churn Label is Yes when the customer left the company this quarter and No when they stayed. "
        f"The file has {ctx['churned']:,} churned customers ({ctx['churn_rate']:.1%}) and {ctx['stayed']:,} retained "
        f"customers ({1 - ctx['churn_rate']:.1%}).")
    R.p("**Leakage removal.** Four columns are removed from the predictors because they reveal the answer: Churn Value "
        "duplicates the target, Churn Score is the output of an IBM predictive model, Churn Reason exists only for "
        "customers who left, and CLTV (customer lifetime value) is computed by IBM formulas that may encode churn. "
        "Identifier and location columns are also dropped. The final predictor set has "
        f"{ctx['n_features']} attributes: {ctx['n_numeric']} numeric and {ctx['n_categorical']} categorical.")

    R.h2("3.3 Data Preprocessing")
    R.p("The exploration script (stage 01) profiles every column. Table 3.3 lists what it found and how each issue "
        "was handled.")
    R.table("quality", "Data-quality checks and handling.",
            ["Check", "Finding", "Handling"],
            [["Missing values", f"Total Charges is blank for {ctx['blank_total']} customers; all have tenure 0",
              "Set to 0: they have not been billed yet. A fixed per-row rule, so it is safe before the split"],
             ["Data types", "Total Charges stored as text", "Converted to numeric"],
             ["Text formatting", "Possible leading/trailing spaces", "Stripped from all text values"],
             ["Duplicates", f"No duplicate customer IDs; {ctx['dup_rows']} rows share identical predictor values",
              "Kept: identical plans are plausible for different customers"],
             ["Churn Reason", f"Empty for all {ctx['stayed']:,} retained customers", "Not used (leakage); shown "
              "in EDA only as context"],
             ["Outliers", "Tenure 0–72 months, monthly charges $18–$119, no impossible values", "No removal needed"],
             ["Collinearity", f"Total Charges correlates with tenure (r = {ctx['corr_tt']:.2f}); the services explain "
              f"Monthly Charges almost fully (R² = {ctx['shap_coll']['r2_monthly_charges_from_services']:.4f})",
              "Kept; regularised and tree models handle it, and SHAP is reported per attribute group"]],
            widths_cm=[3.0, 6.5, 6.5], font_size=8.5)
    R.p("**Train–test split.** Before any data-dependent transformation, the data is split once into a training set "
        f"({ctx['train_n']:,} customers) and a test set ({ctx['test_n']:,} customers) with stratification, so both keep "
        f"the {ctx['churn_rate']:.1%} churn rate. The row indices are saved so every stage and every team member uses "
        "the same split. The test set is not used again until the final evaluation (Section 4.6).")

    R.h2("3.4 Data Transformation")
    R.p("Transformation is done by one scikit-learn ColumnTransformer placed inside every model pipeline:")
    R.bullets([
        f"The {ctx['n_categorical']} categorical attributes are one-hot encoded (one column for Yes/No attributes, one "
        "column per level otherwise).",
        f"The {ctx['n_numeric']} numeric attributes (Tenure Months, Monthly Charges, Total Charges) are standardised.",
        f"The result is a matrix of {ctx['n_encoded']} numeric columns.",
    ])
    R.p("When SMOTE-NC is used it is the first step of the pipeline, working on the original attributes so that it "
        "can treat categories correctly; encoding and scaling follow. Because the pipeline is refitted inside each "
        "cross-validation fold, the encoder, the scaler and the oversampler only ever learn from training-fold rows, and "
        "validation rows are never resampled. This is the leakage-free design required by objective O1.")

    R.h2("3.5 Validation Design")
    R.bullets([
        f"**Hold-out test set:** stratified 80/20 split, seed {ctx['seed']}; used once for the final model only.",
        f"**Cross-validation:** stratified {ctx['folds']}-fold CV on the training set with one fixed seed. Every model "
        "variant is tuned and scored on exactly the same five folds.",
        "**Tuning:** random search with 20 candidate settings per variant; the setting with the best mean main "
        "metric is kept.",
        "**Reporting:** mean and standard deviation of every metric across the five folds.",
    ])

    R.h2("3.6 Imbalance Strategies and Models")
    R.p("Each of the six classifiers is combined with each imbalance strategy: the original data, SMOTE-NC, and class "
        "weights ('balanced' weights; scale_pos_weight = "
        f"{ctx['spw']:.2f} for XGBoost). KNN has no class-weight option, so the comparison has 6 × 3 − 1 = "
        "**17 variants**, plus the two baselines. Table 3.4 lists the hyperparameters searched for each model.")
    R.table("search", "Hyperparameter search spaces (20 random candidates per variant).",
            ["Model", "Fixed settings", "Searched hyperparameters"],
            [["Logistic Regression", "liblinear solver", "C ~ log-uniform(0.001, 100); penalty ∈ {L1, L2}"],
             ["Decision Tree", "CART", "max_depth ∈ {3,4,5,6,8,10,12, none}; min_samples_leaf 1–99; criterion ∈ "
              "{gini, entropy}"],
             ["Random Forest", "300 trees", "max_depth ∈ {4,6,8,10,14, none}; min_samples_leaf 1–29; max_features ∈ "
              "{sqrt, 0.3, 0.5}"],
             ["SVM", "RBF kernel", "C ~ log-uniform(0.01, 100); γ ~ log-uniform(0.001, 1)"],
             ["KNN", "—", "k 5–150; weights ∈ {uniform, distance}; p ∈ {1, 2}"],
             ["XGBoost", "hist trees, log-loss", "trees 100–599; learning rate ~ log-uniform(0.01, 0.3); depth 2–6; "
              "min_child_weight 1–9; subsample 0.6–1.0; colsample 0.5–1.0; λ ~ log-uniform(0.1, 10)"]],
            widths_cm=[3.2, 3.0, 9.8], font_size=8.5)
    R.p(f"In total the search fits 17 variants × 20 candidates × 5 folds = {17 * 20 * 5:,} models.")

    R.h2("3.7 Evaluation Metrics and Frozen Success Criteria")
    R.p(f"**Main metric.** Recall at a {ctx['floor']:.0%} precision floor (Section 2.6). The floor means that at most 3 of "
        "every 10 customers the team contacts would have stayed anyway. It stands in for the retention budget, since "
        "we do not model money directly.")
    R.p("**Supporting metrics.** PR-AUC, ROC-AUC, and precision, recall and F1 at each model's default decision rule "
        "(probability 0.5, or SVM margin 0).")
    R.p("**Freezing the criteria.** To avoid moving the goalposts after seeing results, stage 02 runs only the two "
        "baselines, checks that the floor is reachable on Logistic Regression's out-of-fold predictions, and then "
        "writes the values in Table 3.5 to reports/frozen_criteria.json before any other model is trained. They were "
        "not changed afterwards.")
    R.table("frozen", "Criteria frozen after the baseline run and before tuning.",
            ["Item", "Frozen value", "How it was set"],
            [["Precision floor", f"{ctx['floor']:.0%}", "Working assumption from the proposal; reachable on the "
              f"benchmark (recall {ctx['lr_oof']:.1%} out-of-fold)"],
             ["Minimum improvement margin", f"{ctx['margin']:.3f} ({ctx['margin'] * 100:.1f} recall points)",
              "max(0.02, fold-to-fold SD of the benchmark's main metric)"],
             ["Success threshold", f"{ctx['success_threshold']:.3f}", "Benchmark CV mean "
              f"({ctx['lr_cv']:.3f}) + margin"],
             ["ROC-AUC target", f"≥ {ctx['roc_target']:.3f}", "Benchmark CV mean"],
             ["PR-AUC target", f"≥ {ctx['pr_target']:.3f}", "Benchmark CV mean"],
             ["Selection rule", "See text", "Highest CV main metric; near-ties broken by interpretability"]],
            widths_cm=[4.0, 4.2, 7.8], font_size=8.5)
    R.p("**Selection rule.** All 17 variants are ranked by mean CV recall at the floor. Every variant within the "
        "frozen margin of the top score is treated as statistically tied, and among the tied variants we choose the "
        "easiest to explain, in the order Logistic Regression, Decision Tree, Random Forest, XGBoost, KNN, SVM. "
        "This puts the proposal's rule into practice: choose the final model on performance, improvement over the "
        "baselines and ease of explanation.")
    R.p("**Success criteria.** (1) The best model beats the dummy baseline and Logistic Regression on recall at the "
        "floor; (2) the gain over Logistic Regression exceeds the frozen margin and the fold-to-fold SD; (3) the "
        "selected model meets the ROC-AUC and PR-AUC targets; (4) test results are reported with bootstrap 95% "
        "confidence intervals; (5) SHAP identifies the attributes that drive predictions; (6) the demo runs without "
        "errors and shows a calibrated risk score with its main factors.")

    R.h2("3.8 Final Model, Calibration and Risk Thresholds")
    R.p("The selected variant is refitted on the whole training set. Its out-of-fold training scores (from the same "
        "five folds) are used to fit a Platt calibrator, which turns raw scores into realistic probabilities. Two "
        "thresholds on the calibrated probability are then frozen, still without touching the test set:")
    R.bullets([
        f"**High risk (call list):** the probability at which out-of-fold precision reaches the {ctx['floor']:.0%} floor.",
        f"**Medium risk (watch list):** the average churn rate ({ctx['churn_rate']:.1%}); customers above it are "
        "riskier than average.",
        "**Low risk:** everyone else.",
    ])
    R.p("Finally the calibrated model scores the test set once. We report the main and supporting metrics, the "
        "confusion matrix at the high-risk threshold, a calibration curve, cumulative gains, and 95% bootstrap "
        f"confidence intervals from {ctx['n_boot']:,} stratified resamples of the test customers.")

    R.h2("3.9 Interpretation and Sensitive-Attribute Check")
    R.p("The final model is explained with the SHAP explainer that suits its family (Linear SHAP for Logistic "
        "Regression, Tree SHAP for tree models, Kernel SHAP otherwise). SHAP values of the one-hot columns of one "
        "attribute are summed, which is exact because SHAP values are additive, so each business attribute gets one "
        "contribution. Strongly related attributes are then summed into eight attribute groups (for example, Monthly "
        "Charges together with the services that make up the bill, and Tenure together with Total Charges), because "
        "the model cannot separate their individual effects (Section 4.7). Global importance is computed on the test "
        "set, and the direction of each group's effect is shown as its average SHAP value per customer segment. Local "
        "explanations are shown for two hypothetical customers rather than real rows, in line with the decision not "
        "to publish row-level data.")
    R.p("Gender and Senior Citizen are demographic attributes. We keep them in the frozen design, but check (a) "
        "whether the model performs differently for these groups on the test set and (b) how cross-validated "
        "performance changes when they are removed. This check informs recommendations only; it does not change the "
        "final model.")

    R.h2("3.10 Tools and Reproducibility")
    R.p("The project is written in Python 3.10 with pandas, scikit-learn 1.7, imbalanced-learn 0.14, XGBoost 3.2, "
        "SHAP 0.49, matplotlib and Streamlit 1.65 (exact versions in requirements.txt). A single random seed "
        f"({ctx['seed']}) controls the split, the folds, the samplers and the models. The split indices, frozen "
        "criteria, best hyperparameters and final model are saved to disk, and scripts/run_all.py reruns every "
        "stage in order.")
