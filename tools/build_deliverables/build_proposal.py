"""Build the project proposal (DOCX) from the group's proposal text. Usage: python build_proposal.py <project_root>

The wording follows the "Claude proposal" tab of the group's proposal document (due 18 October 2026).
The only changes are reference details that were wrong or incomplete in the original (see the closing note).
"""
import sys
from pathlib import Path

from docx.shared import Pt

from docx_helpers import Report
from report_ch6 import REFERENCES

ROOT = Path(sys.argv[1])
TITLE = "Predicting Telecom Customer Churn with Explainable Machine Learning"


def ref(prefix):
    hits = [r for r in REFERENCES if r.startswith(prefix)]
    if len(hits) != 1:
        raise KeyError(prefix)
    return hits[0]


PROPOSAL_REFS = [
    ref("Breiman, L. (2001)"),
    ref("Chawla, N. V."),
    ref("Chen, T., & Guestrin"),
    ref("Fayyad, U."),
    ref("Gallo, A."),
    ref("Lundberg, S. M., & Lee"),
    ref("Macko, S."),
    ref("Saito, T."),
    ref("Saleh, S."),
    "Scikit-learn developers. (n.d.). __Common pitfalls and recommended practices__. "
    "https://scikit-learn.org/stable/common_pitfalls.html",
    ref("TanKY."),
    ref("Wagh, S. K."),
]


def title_page(R):
    d = R.doc
    for _ in range(2):
        d.add_paragraph()
    R.p("BINUS UNIVERSITY", align="center", size=14).runs[0].bold = True
    R.p("School of Computer Science", align="center", size=12)
    R.p("COMP6140001 – Data Mining  ·  Final Project", align="center", size=12)
    d.add_paragraph()
    R.p("PROJECT PROPOSAL", align="center", size=13).runs[0].bold = True
    para = R.p(TITLE, align="center", size=20)
    para.runs[0].bold = True
    para.runs[0].font.name = "Cambria"
    para.paragraph_format.space_after = Pt(4)
    R.p("Customer Churn Intervention System", align="center", size=13).runs[0].italic = True
    d.add_paragraph()
    R.p("Group members", align="center", size=12).runs[0].bold = True
    R.table("cover", None, ["No.", "Full name", "Student ID (NIM)"],
            [[str(i), "[Full name]", "[NIM]"] for i in range(1, 6)], widths_cm=[1.2, 8.0, 5.0], font_size=10)
    d.add_paragraph()
    R.p("Class: [LA01 / LB01 / LC01 / LD01]   ·   Academic Year 2026/2027, Odd Term", align="center", size=11)
    R.p("Submitted: October 2026", align="center", size=11)


def body(R):
    R.page_break()
    R.h2("1. Problem Statement")
    R.p("We will build and compare classification models that predict which telecom customers are likely to churn, "
        "using the IBM Telco Customer Churn dataset. Churn means a customer stops using a service or switches "
        "provider, and each loss removes recurring revenue. Keeping a customer is usually cheaper than winning a new "
        "one, although the gap depends on the business (Gallo, 2014; Saleh & Saha, 2023). A company that can spot "
        "likely leavers early can call them, offer a discount or suggest a better-fitting plan.")
    R.p("The two kinds of error cost different things. Missing a customer who leaves loses revenue. Flagging a "
        "customer who would have stayed wastes a retention offer. We design the evaluation around that trade-off. "
        "The project covers data preparation, modelling, evaluation and explanation. It does not include a live "
        "prediction system or real retention campaigns.")

    R.h2("2. Objectives and Expected Outputs")
    R.p("**O1. Preprocessing.** Build one reproducible pipeline for cleaning, encoding and scaling. The train-test "
        "split comes first. Preprocessing and SMOTE are fitted on training data only, inside each cross-validation "
        "fold. __KDD stages: Selection, Preprocessing, Transformation.__")
    R.p("**O2. Model comparison.** Train six classifiers (Logistic Regression, Decision Tree, Random Forest, SVM, "
        "KNN, XGBoost) and a dummy baseline under identical splits and metrics. Logistic Regression also serves as "
        "the simple benchmark. Handle class imbalance with SMOTE, class weights and the original data as a "
        "reference. Check: one table reports recall at the precision floor, PR-AUC, ROC-AUC, precision, recall and "
        "F1 (mean and standard deviation across folds) for every model. __KDD stage: Data Mining.__")
    R.p("**O3. Evaluation.** Show that the best model beats both the dummy baseline and Logistic Regression on "
        "recall at the precision floor, by more than the fold-to-fold variation. __KDD stage: Evaluation.__")
    R.p("**O4. Interpretation.** Explain the best model with SHAP and present it in a Streamlit demo that shows a "
        "customer's churn risk and main contributing factors. __KDD stage: Interpretation.__")
    R.p("**Deliverables:** proposal, final report, slides, demo video, source code in a public repository, public "
        "dataset link, AI Use Declaration, and the pipeline, comparison table, SHAP results and Streamlit demo.")
    R.p("**Demo scope:** the user enters attributes such as contract type, tenure, services and monthly charges. "
        "The app returns a risk score, a risk label and the top factors that raise or lower the risk. It is a "
        "prototype, not a live deployment.")
    R.p("**Out of scope:** live deployment or real retention campaigns, monetary cost-benefit modelling, time-based "
        "churn analysis (the data has no time dimension) and external datasets.")

    R.h2("3. Dataset")
    R.p("**Source.** IBM published the Telco Customer Churn sample as part of its Cognos Analytics sample data "
        "(Macko, 2019). It describes a fictional telecom company that provided home phone and internet services to "
        "7,043 customers in California in one quarter. The records are sample data, not real customers. We use the "
        "file Telco_customer_churn.xlsx from the Kaggle dataset \"Telco customer churn: IBM dataset\" (TanKY, "
        "2020), downloaded on 12 October 2026. Every count in the report comes from this file.")
    R.p("**Contents.** The file has 7,043 rows and 33 columns, one row per customer. The columns fall into five "
        "groups:")
    R.bullets([
        "Identifiers and location: CustomerID, Count, Country, State, City, Zip Code, Lat Long, Latitude, Longitude",
        "Demographics: Gender, Senior Citizen, Partner, Dependents",
        "Services: Phone Service, Multiple Lines, Internet Service, Online Security, Online Backup, Device "
        "Protection, Tech Support, Streaming TV, Streaming Movies",
        "Account and billing: Tenure Months, Contract, Paperless Billing, Payment Method, Monthly Charges, Total "
        "Charges",
        "Churn outcomes: Churn Label, Churn Value, Churn Score, CLTV, Churn Reason",
    ])
    R.p("**Target.** Churn Label is the target: Yes means the customer left this quarter, No means they stayed. "
        "Churn Value is the same flag coded 1 and 0. The file has 1,869 churned customers (26.5%) and 5,174 "
        "retained customers (73.5%), so the classes are imbalanced.")
    R.p("**Leakage removal.** We remove four columns from the predictors so the model cannot see the answer: Churn "
        "Value (duplicates the target), Churn Score (produced by an IBM predictive model), Churn Reason (exists only "
        "for customers who left) and CLTV (derived from IBM formulas that may encode churn). We also drop "
        "CustomerID, Count and all location fields before modelling.")
    R.p("**Data quality.** During Phase 1 we will count missing values and report them. We expect some blank Total "
        "Charges entries for customers with zero tenure, and will state how we handle them. Gender and Senior "
        "Citizen are demographic attributes. We will decide whether to keep them and check whether performance "
        "differs across these groups.")
    R.p("**Licensing.** The IBM page shows a general IBM Community copyright notice and states no licence for the "
        "dataset. The Kaggle page lists the licence as \"Other (specified in description)\", yet the description "
        "gives no terms. Neither source clearly grants redistribution rights, so we use the data for academic study "
        "only, link to the Kaggle page and do not re-host the file. IBM calls the company fictional, so the IDs and "
        "locations do not identify real people. We still drop them and show no row-level examples in the report or "
        "repository.")
    R.p("**Limitations.**", keep_next=True)
    R.bullets([
        "The data is sample data for a fictional company, so findings may not transfer to real customers.",
        "It covers one company, one region and one quarter, with no time dimension.",
        "It is a snapshot taken after some customers had already left. Features such as tenure and total charges "
        "run up to the exit date, so the model classifies customers in this snapshot rather than forecasting a "
        "future quarter.",
        "About 27% of customers churn, so accuracy alone misleads.",
        "Our results apply only to this file and the methods below.",
    ])

    R.h2("4. Methodology and Baseline")
    R.p("**4.1 KDD stages.** We follow the KDD process of Fayyad et al. (1996): Selection (choose and understand the "
        "IBM dataset), Preprocessing (clean it), Transformation (encode and scale), Data Mining (train the models), "
        "and Interpretation and Evaluation (compare the models and explain the best one with SHAP).")
    R.p("**4.2 Validation design.** We split the data 80/20 with stratification, so both parts keep the 26.5% churn "
        "rate. Encoding, scaling and SMOTE sit inside one pipeline that is refitted on the training portion of "
        "every fold, so validation data never influences preprocessing (Scikit-learn developers, n.d.). We tune "
        "hyperparameters with stratified five-fold cross-validation. The test set stays untouched until final "
        "evaluation.")
    R.p("**4.3 Class imbalance and explainability.** We compare three approaches: the original data, SMOTE "
        "oversampling (Chawla et al., 2002) and class weighting. Because the data mixes numeric and categorical "
        "features, we use a SMOTE variant that supports categories. Class weighting is skipped for KNN, which has "
        "no such option. We explain predictions with SHAP (Lundberg & Lee, 2017). SHAP shows how features push a "
        "prediction up or down, not whether they cause churn.")
    R.p("**4.4 Models.** We compare six models from four families: linear (Logistic Regression), tree-based "
        "(Decision Tree, Random Forest), distance-based (SVM, KNN) and boosting (XGBoost) (Breiman, 2001; Chen & "
        "Guestrin, 2016).")
    R.p("**4.5 Baselines.** A dummy model that predicts by class frequency sets the floor. Logistic Regression is "
        "the simple, interpretable benchmark. We choose the final model on its performance, its improvement over "
        "both baselines and how easy it is to explain.")

    R.h2("5. Evaluation Metrics and Success Criteria")
    R.p("**Main metric: recall at a precision floor.** Every model gives each customer a churn score between 0 and "
        "1. We rank customers from the highest score down and flag them until precision falls to a floor of 70%, "
        "so at most 3 in 10 flagged customers would have stayed anyway. We then measure the share of all real "
        "churners we caught (recall). Higher recall at the same floor is better. The floor stands in for retention "
        "cost, since we do not model money directly.")
    R.p("**Setting the floor.** The 70% floor is a working assumption. We will check it against out-of-fold "
        "predictions on the training data, then freeze it and the minimum improvement over Logistic Regression in "
        "the decision log before tuning the other models. We never adjust either after seeing test results.")
    R.p("**Why not accuracy.** A model that labels everyone \"stays\" is right 73.5% of the time yet catches no "
        "churners.")
    R.p("**Supporting metrics.** Precision is the share of flagged customers who really churn. Recall is the share "
        "of real churners that get flagged. ROC-AUC summarises how well the model orders all customers. PR-AUC and "
        "the precision-recall curve show the trade-off at every cut-off and are more informative than ROC on "
        "imbalanced data (Saito & Rehmsmeier, 2015).")
    R.p("**Success criteria.**", keep_next=True)
    R.bullets([
        "The best model beats the dummy baseline and Logistic Regression on recall at the floor.",
        "The gain over Logistic Regression exceeds both the fold-to-fold standard deviation and the margin frozen "
        "earlier.",
        "ROC-AUC and PR-AUC targets are set after the baseline run.",
        "Test results come with bootstrap confidence intervals, because the test set holds only about 1,400 "
        "customers.",
        "SHAP identifies the features that drive predictions.",
        "The Streamlit demo runs without errors, accepts customer details and shows a calibrated risk score with "
        "its main factors. We calibrate the final model because SMOTE and class weights distort raw probabilities.",
    ])
    R.p("**Fair comparison.** All models share the same stratified 80/20 split, the same five folds, the same random "
        "seed, the same preprocessing logic and the same tuning procedure. We report the mean and standard "
        "deviation across folds and evaluate the test set once per final model.")

    R.h2("6. Implementation Plan")
    R.p("The project runs about nine weeks, from 19 October to 20 December 2026, so most work is done before January "
        "exams. Each phase has one owner and one reviewer, and each phase needs the previous one finished. The "
        "preprocessing pipeline must be final before any models are compared, otherwise the results would not be "
        "fair.")
    R.set_chapter(6)
    R.table("plan", "Implementation plan (owners and reviewers to be filled in by the group).",
            ["Phase", "Main activities", "Dates (2026)", "Owner", "Reviewer"],
            [["1. Selection and understanding", "Explore the dataset, check missing values and data issues",
              "Oct 19–25", "[name]", "[name]"],
             ["2. Cleaning and preprocessing", "Clean, encode and scale; build the split and pipeline",
              "Oct 26 – Nov 8", "[name]", "[name]"],
             ["3. Model training", "Train six models, test imbalance methods, tune", "Nov 9–29", "[name]", "[name]"],
             ["4. Evaluation", "Compare models, pick the best, run SHAP; start drafting the report",
              "Nov 30 – Dec 6", "[name]", "[name]"],
             ["5. Demo and documentation", "Build the Streamlit demo; finish report, slides, video and AI Use "
              "Declaration", "Dec 7–13", "[name]", "[name]"],
             ["6. Testing and final review", "Test the demo, fix errors, check all required files", "Dec 14–20",
              "[name]", "[name]"]],
            widths_cm=[3.6, 6.2, 2.4, 1.8, 1.8], font_size=9)
    R.p("**Tools and collaboration.** We use Python, pandas, scikit-learn, imbalanced-learn, SHAP and Streamlit. "
        "GitHub stores the code and tracks changes. We fix random seeds and record library versions for "
        "reproducibility. A shared decision log records experiments, modelling decisions and any AI assistance, "
        "which feeds the final report and AI Use Declaration.")
    R.p("**Risks and backup plans.** The main risks are data problems, slow model training, difficulty building the "
        "demo and exam pressure. If we fall behind, we reduce hyperparameter tuning and keep the demo simple, and we "
        "finish the model evaluation and required deliverables first. The last week is reserved for debugging and "
        "review.")
    R.p("**Submission plan.** The proposal is due on 18 October 2026. Our internal target for the report, slides, "
        "demo video, source code, dataset links and AI Use Declaration is 13 December, with final review by 20 "
        "December. We will replace these targets with the official deadlines once they are announced.")


def references(R):
    import re
    R.h2("7. References")
    for entry in PROPOSAL_REFS:
        m = re.search(r"https?://\S+$", entry)
        text, url = (entry[:m.start()], m.group(0)) if m else (entry, None)
        para = R.p(text, align="left")
        if url:
            R.hyperlink(para, url)
        para.paragraph_format.left_indent = Pt(24)
        para.paragraph_format.first_line_indent = Pt(-24)
        para.paragraph_format.space_after = Pt(4)
    R.p("")
    note = R.p("Note on this copy: the text is the group's proposal as written. Two reference entries were completed "
               "afterwards. Saleh & Saha (2023) was listed under the title \"Customer churn prediction in telecom "
               "industry using tabular ML models\"; the linked article's actual title, volume and DOI are given above. "
               "The author list and volume of Wagh et al. (2024) were also filled in.", size=9)
    note.runs[0].italic = True


def main():
    R = Report()
    title_page(R)
    body(R)
    references(R)
    out = ROOT / "deliverables" / "Project_Proposal.docx"
    R.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
