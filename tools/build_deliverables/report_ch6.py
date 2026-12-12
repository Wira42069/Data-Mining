"""Chapter 6 (Appendix), references and the AI-use declaration draft."""
import json

from docx.shared import Pt

from report_ch45 import APP_URL, REPO_URL

DATASET_URL = "https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset"

REFERENCES = [
    "Ahmad, A. K., Jafar, A., & Aljoumaa, K. (2019). Customer churn prediction in telecom using machine learning in big data platform. __Journal of Big Data, 6__, Article 28. https://doi.org/10.1186/s40537-019-0191-6",
    "Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. __Journal of Machine Learning Research, 13__, 281–305. https://jmlr.org/papers/v13/bergstra12a.html",
    "Breiman, L. (2001). Random forests. __Machine Learning, 45__(1), 5–32. https://doi.org/10.1023/A:1010933404324",
    "Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). __Classification and regression trees__. Wadsworth.",
    "Burez, J., & Van den Poel, D. (2009). Handling class imbalance in customer churn prediction. __Expert Systems with Applications, 36__(3), 4626–4636. https://doi.org/10.1016/j.eswa.2008.05.027",
    "Cawley, G. C., & Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. __Journal of Machine Learning Research, 11__, 2079–2107. https://jmlr.org/papers/v11/cawley10a.html",
    "Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic minority over-sampling technique. __Journal of Artificial Intelligence Research, 16__, 321–357. https://doi.org/10.1613/jair.953",
    "Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In __Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining__ (pp. 785–794). https://doi.org/10.1145/2939672.2939785",
    "Cortes, C., & Vapnik, V. (1995). Support-vector networks. __Machine Learning, 20__(3), 273–297. https://doi.org/10.1007/BF00994018",
    "Coussement, K., Lessmann, S., & Verstraeten, G. (2017). A comparative analysis of data preparation algorithms for customer churn prediction: A case study in the telecommunication industry. __Decision Support Systems, 95__, 27–36. https://doi.org/10.1016/j.dss.2016.11.007",
    "Cover, T., & Hart, P. (1967). Nearest neighbor pattern classification. __IEEE Transactions on Information Theory, 13__(1), 21–27. https://doi.org/10.1109/TIT.1967.1053964",
    "De Caigny, A., Coussement, K., & De Bock, K. W. (2018). A new hybrid classification algorithm for customer churn prediction based on logistic regression and decision trees. __European Journal of Operational Research, 269__(2), 760–772. https://doi.org/10.1016/j.ejor.2018.02.009",
    "Efron, B., & Tibshirani, R. J. (1993). __An introduction to the bootstrap__. Chapman & Hall.",
    "Fayyad, U., Piatetsky-Shapiro, G., & Smyth, P. (1996). From data mining to knowledge discovery in databases. __AI Magazine, 17__(3), 37–54. https://doi.org/10.1609/aimag.v17i3.1230",
    "Gallo, A. (2014, October 29). The value of keeping the right customers. __Harvard Business Review__. https://hbr.org/2014/10/the-value-of-keeping-the-right-customers",
    "Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In __Advances in Neural Information Processing Systems 35__ (Datasets and Benchmarks Track). https://arxiv.org/abs/2207.08815",
    "Han, J., Kamber, M., & Pei, J. (2011). __Data mining: Concepts and techniques__ (3rd ed.). Morgan Kaufmann.",
    "Hanley, J. A., & McNeil, B. J. (1982). The meaning and use of the area under a receiver operating characteristic (ROC) curve. __Radiology, 143__(1), 29–36. https://doi.org/10.1148/radiology.143.1.7063747",
    "Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. __Nature, 637__(8045), 319–326. https://doi.org/10.1038/s41586-024-08328-6",
    "Hosmer, D. W., Lemeshow, S., & Sturdivant, R. X. (2013). __Applied logistic regression__ (3rd ed.). Wiley.",
    "Kimball, R., & Ross, M. (2013). __The data warehouse toolkit: The definitive guide to dimensional modeling__ (3rd ed.). Wiley.",
    "Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. In __Proceedings of the 14th International Joint Conference on Artificial Intelligence__ (pp. 1137–1143). Morgan Kaufmann.",
    "Lemaître, G., Nogueira, F., & Aridas, C. K. (2017). Imbalanced-learn: A Python toolbox to tackle the curse of imbalanced datasets in machine learning. __Journal of Machine Learning Research, 18__(17), 1–5. https://jmlr.org/papers/v18/16-365.html",
    "Lemmens, A., & Croux, C. (2006). Bagging and boosting classification trees to predict churn. __Journal of Marketing Research, 43__(2), 276–286. https://doi.org/10.1509/jmkr.43.2.276",
    "Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In __Advances in Neural Information Processing Systems 30__ (pp. 4765–4774). https://arxiv.org/abs/1705.07874",
    "Macko, S. (2019, July 11). Telco customer churn. __IBM Community__. https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113",
    "Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. __Journal of Machine Learning Research, 12__, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html",
    "Platt, J. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In A. Smola, P. Bartlett, B. Schölkopf, & D. Schuurmans (Eds.), __Advances in large margin classifiers__ (pp. 61–74). MIT Press.",
    "Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. __Nature Machine Intelligence, 1__(5), 206–215. https://doi.org/10.1038/s42256-019-0048-x",
    "Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. __PLOS ONE, 10__(3), Article e0118432. https://doi.org/10.1371/journal.pone.0118432",
    "Saleh, S., & Saha, S. (2023). Customer retention and churn prediction in the telecommunication industry: A case study on a Danish university. __SN Applied Sciences, 5__(7). https://doi.org/10.1007/s42452-023-05389-6",
    "Scikit-learn developers. (n.d.). __Common pitfalls and recommended practices__. Retrieved December 4, 2026, from https://scikit-learn.org/stable/common_pitfalls.html",
    "TanKY. (2020). __Telco customer churn: IBM dataset__ [Data set]. Kaggle. Retrieved October 12, 2026, from https://www.kaggle.com/datasets/yeanzc/telco-customer-churn-ibm-dataset",
    "Vafeiadis, T., Diamantaras, K. I., Sarigiannidis, G., & Chatzisavvas, K. C. (2015). A comparison of machine learning techniques for customer churn prediction. __Simulation Modelling Practice and Theory, 55__, 1–9. https://doi.org/10.1016/j.simpat.2015.03.003",
    "Van Calster, B., McLernon, D. J., van Smeden, M., Wynants, L., & Steyerberg, E. W. (2019). Calibration: The Achilles heel of predictive analytics. __BMC Medicine, 17__, Article 230. https://doi.org/10.1186/s12916-019-1466-7",
    "Verbeke, W., Dejaeger, K., Martens, D., Hur, J., & Baesens, B. (2012). New insights into churn prediction in the telecommunication sector: A profit driven data mining approach. __European Journal of Operational Research, 218__(1), 211–229. https://doi.org/10.1016/j.ejor.2011.09.031",
    "Wagh, S. K., Andhale, A. A., Wagh, K. S., Pansare, J. R., Ambadekar, S. P., & Gawande, S. H. (2024). Customer churn prediction in telecom sector using machine learning techniques. __Results in Control and Optimization, 14__, Article 100342. https://doi.org/10.1016/j.rico.2023.100342",
]


def chapter6(R, ctx):
    R.set_chapter(6)
    R.h1("Chapter 6  Appendix")
    R.h2("6.1 Public Links")
    R.p("All links below must be set to “Anyone with the link can view” so that no login is required.")
    R.table("links", "Publicly accessible project files.",
            ["Item", "Link", "Notes"],
            [["Presentation slides", "[paste Google Slides / Drive link]", "deliverables/Churn_Retention_Slides.pptx"],
             ["Dataset", DATASET_URL, "Public Kaggle page of the IBM Telco Customer Churn data (not re-hosted, see 3.2)"],
             ["Source code", REPO_URL, "Includes README with run instructions"],
             ["Live demo", APP_URL, "Streamlit Community Cloud; may take a minute to wake up"],
             ["Demo video", "[paste YouTube / Drive link]", "Script in docs/demo_video_script.md"]],
            widths_cm=[3.4, 7.2, 5.4], font_size=9)

    R.h2("6.2 How to Run the Source Code")
    R.p("Requirements: Python 3.10 or newer and about 2 GB of free memory. From the project folder:")
    R.code("""
python -m venv .venv
.venv\\Scripts\\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_all.py          # all stages incl. download (see the runtime note below)
streamlit run app/streamlit_app.py # opens the demo at http://localhost:8501
python -m pytest                   # automated tests, under a minute
""")
    R.p(f"**Runtime.** With one CPU core (CHURN_N_JOBS=1) the full pipeline takes about {ctx['runtime_text']}; "
        f"stage 03 (model comparison) and stage 07 (robustness checks) take most of it. The test suite has "
        f"{ctx['n_tests']} tests.")
    R.p("Each stage can also be run on its own, for example python scripts/04_select_and_test.py. "
        "Set the environment variable CHURN_N_JOBS to use more CPU cores on a machine with more memory. Stages 03 "
        "and 07 save each finished unit of work, so an interrupted run continues where it stopped. The automated "
        "tests check data cleaning and validation, the saved split, the main metric (including when the precision "
        "floor cannot be reached), the selection rule, scaling before SMOTE-NC, the one-hot column bookkeeping, SHAP "
        "additivity, the saved model's risk bands and calibration, the demo's file checks and value calculations, and "
        "a small end-to-end run of the pipeline.")
    R.table("repo", "Repository layout.",
            ["Path", "Contents"],
            [["src/", "Reusable modules: config, data loading and cleaning, preprocessing, models, metrics, "
                      "selection rule, calibrated final model, SHAP explainer, demo scoring logic, plotting style"],
             ["scripts/", "Numbered pipeline stages 00–07 and run_all.py"],
             ["tests/", "Automated tests (pytest)"],
             ["app/streamlit_app.py", "Demo application (logic in src/scoring.py); app/requirements.txt is the "
                                      "lighter package list used by Streamlit Community Cloud"],
             ["notebooks/KDD_walkthrough.ipynb", "Guided tour of the outputs, stage by stage"],
             ["reports/figures, reports/tables", "Every figure and table used in this report"],
             ["reports/frozen_criteria.json", "Criteria frozen before tuning"],
             ["models/", "Train/test split indices, best hyperparameters, final model, SHAP background rows"],
             ["docs/", "Decision log (v1 and v2 decisions) and demo video script"],
             ["tools/build_deliverables/", "Rebuilds this report, the slides and the demo screenshots from the outputs"],
             ["deliverables/", "Project proposal, final report, slides and screenshots"]],
            widths_cm=[5.2, 10.8], font_size=9)

    R.h2("6.3 Selected Hyperparameters")
    rows = []
    for name, spec in ctx["best_params"].items():
        params = ", ".join(f"{k}={_fmt(v)}" for k, v in spec["params"].items())
        rows.append([name, params])
    R.table("params", "Best hyperparameters found by random search for each variant.",
            ["Variant", "Hyperparameters"], rows, widths_cm=[5.0, 11.0], font_size=8)

    R.h2("6.4 AI Use Declaration (DRAFT – for the group to review and complete)")
    R.p("__This draft records how an AI assistant was used so that the group can review, correct and complete it "
        "before submission. Edit it to reflect what each member actually did.__")
    R.table("ai", "Draft record of AI assistance.",
            ["Item", "Draft entry"],
            [["Tool", "Claude (Anthropic), used through Claude Code, an AI coding assistant, in December 2026."],
             ["What the AI produced", "From the group's proposal and the assignment brief, the assistant wrote the "
              "source code (pipeline stages, evaluation, SHAP explanations, Streamlit demo, notebook, README), ran "
              "the experiments on a group member's computer, generated the figures, and drafted this report, the "
              "presentation slides and the demo video script."],
             ["What the group did", "[To complete: e.g. wrote the proposal and chose the dataset, the main metric and "
              "the validation design; reviewed and tested the code; checked the numbers; edited the report and slides; "
              "presented and recorded the demo.]"],
             ["How outputs were verified", "[To complete: e.g. reran scripts/run_all.py and compared results; read each "
              "cited source; checked every figure against the tables.]"],
             ["Items flagged for checking", "The proposal listed Saleh & Saha (2023) under the title 'Customer churn "
              "prediction in telecom industry using tabular ML models'. The linked article (PMC10239051) is actually "
              "titled 'Customer retention and churn prediction in the telecommunication industry: a case study on a "
              "Danish university'; the reference list uses the corrected title and DOI. All numbers in this report "
              "come from the pipeline outputs in reports/."],
             ["Declaration", "[To complete and sign by all members.]"]],
            widths_cm=[4.0, 12.0], font_size=9)


def references(R, ctx):
    """APA reference list (placed after Chapter 5, before the appendix); URLs are clickable."""
    import re
    R.h1("References")
    for ref in REFERENCES:
        m = re.search(r"https?://\S+$", ref)
        text, url = (ref[:m.start()], m.group(0)) if m else (ref, None)
        para = R.p(text, align="left")
        if url:
            R.hyperlink(para, url)
        para.paragraph_format.left_indent = Pt(24)
        para.paragraph_format.first_line_indent = Pt(-24)
        para.paragraph_format.space_after = Pt(4)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)
