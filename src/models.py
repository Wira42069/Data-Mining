"""
KDD stage 4: Data Mining - the model zoo.

Six classifiers from four families are each combined with up to three ways of
handling the 26.5% / 73.5% class imbalance:

    none          train on the original class distribution
    smote         oversample churners with SMOTENC (SMOTE for mixed numeric +
                  categorical data) inside the pipeline, so only training folds
                  are resampled
    class_weight  give churners a larger weight in the loss
                  (KNN has no such option, so it is skipped)

build_pipeline() returns an unfitted imbalanced-learn Pipeline:
    scale numerics -> [SMOTENC] -> one-hot encode categoricals -> classifier
Numerics are scaled before SMOTENC so its neighbour search is not dominated by
Total Charges (see src/features.py).
"""
from __future__ import annotations

from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from . import config
from .features import build_cat_encoder, build_numeric_scaler

RS = config.RANDOM_STATE

MODEL_NAMES = ["Logistic Regression", "Decision Tree", "Random Forest", "SVM", "KNN", "XGBoost"]
STRATEGIES = ["none", "smote", "class_weight"]
STRATEGY_LABELS = {"none": "Original data", "smote": "SMOTENC", "class_weight": "Class weights"}

# Model family, used in the report to show that the comparison is diverse.
MODEL_FAMILY = {
    "Logistic Regression": "Linear",
    "Decision Tree": "Tree-based",
    "Random Forest": "Tree-based (bagging ensemble)",
    "SVM": "Kernel / distance-based",
    "KNN": "Distance-based (instance-based)",
    "XGBoost": "Boosting ensemble",
}


def variant_name(model_name: str, strategy: str) -> str:
    return f"{model_name} | {STRATEGY_LABELS[strategy]}"


def supports(model_name: str, strategy: str) -> bool:
    """KNN cannot weight classes, so the class_weight variant does not exist for it."""
    return not (model_name == "KNN" and strategy == "class_weight")


def make_estimator(model_name: str, strategy: str, scale_pos_weight: float = 1.0):
    """Create one classifier with sensible fixed settings; tuned settings come from SEARCH_SPACES."""
    balanced = "balanced" if strategy == "class_weight" else None

    if model_name == "Logistic Regression":
        return LogisticRegression(solver="liblinear", max_iter=2000,
                                  class_weight=balanced, random_state=RS)
    if model_name == "Decision Tree":
        return DecisionTreeClassifier(class_weight=balanced, random_state=RS)
    if model_name == "Random Forest":
        return RandomForestClassifier(n_estimators=300, class_weight=balanced,
                                      n_jobs=1, random_state=RS)
    if model_name == "SVM":
        # No probability=True: the RBF-SVM margin (decision_function) is used as the
        # churn score, and the final model is calibrated separately if SVM wins.
        return SVC(kernel="rbf", class_weight=balanced, random_state=RS)
    if model_name == "KNN":
        return KNeighborsClassifier()
    if model_name == "XGBoost":
        return XGBClassifier(
            tree_method="hist", eval_metric="logloss", n_jobs=1, random_state=RS,
            # XGBoost's form of class weighting: up-weight the positive class.
            scale_pos_weight=scale_pos_weight if strategy == "class_weight" else 1.0,
        )
    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(model_name: str, strategy: str, scale_pos_weight: float = 1.0,
                   categorical: list[str] | None = None,
                   numeric: list[str] | None = None) -> ImbPipeline:
    """
    Leak-free pipeline: everything that learns from data is refitted inside each CV fold.

    `categorical` / `numeric` override the column lists (attribute checks in stages 06/07).
    """
    categorical = config.CATEGORICAL_FEATURES if categorical is None else list(categorical)
    numeric = config.NUMERIC_FEATURES if numeric is None else list(numeric)
    steps = [("scale_num", build_numeric_scaler(categorical, numeric))]
    if strategy == "smote":
        steps.append(("smote", SMOTENC(categorical_features=categorical, random_state=RS)))
    steps.append(("prep", build_cat_encoder(categorical, numeric)))
    steps.append(("clf", make_estimator(model_name, strategy, scale_pos_weight)))
    return ImbPipeline(steps)


def build_dummy() -> ImbPipeline:
    """Baseline that guesses 'churn' at random with the training churn rate (about 26.5%)."""
    return ImbPipeline([
        ("scale_num", build_numeric_scaler()),
        ("prep", build_cat_encoder()),
        ("clf", DummyClassifier(strategy="stratified", random_state=RS)),
    ])


def build_lr_benchmark() -> ImbPipeline:
    """Plain Logistic Regression (default C=1, original data): the simple benchmark."""
    return ImbPipeline([
        ("scale_num", build_numeric_scaler()),
        ("prep", build_cat_encoder()),
        ("clf", LogisticRegression(solver="liblinear", max_iter=2000, random_state=RS)),
    ])


# ---------------------------------------------------------------------------
# Hyperparameter search spaces (sampled by RandomizedSearchCV)
# ---------------------------------------------------------------------------
SEARCH_SPACES = {
    "Logistic Regression": {
        "clf__C": loguniform(1e-3, 1e2),          # inverse regularisation strength
        "clf__penalty": ["l1", "l2"],
    },
    "Decision Tree": {
        "clf__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
        "clf__min_samples_leaf": randint(1, 100),
        "clf__criterion": ["gini", "entropy"],
    },
    "Random Forest": {
        "clf__max_depth": [4, 6, 8, 10, 14, None],
        "clf__min_samples_leaf": randint(1, 30),
        "clf__max_features": ["sqrt", 0.3, 0.5],
    },
    "SVM": {
        "clf__C": loguniform(1e-2, 1e2),
        "clf__gamma": loguniform(1e-3, 1e0),
    },
    "KNN": {
        "clf__n_neighbors": randint(5, 151),
        "clf__weights": ["uniform", "distance"],
        "clf__p": [1, 2],                          # Manhattan or Euclidean distance
    },
    "XGBoost": {
        "clf__n_estimators": randint(100, 600),
        "clf__learning_rate": loguniform(1e-2, 3e-1),
        "clf__max_depth": randint(2, 7),
        "clf__min_child_weight": randint(1, 10),
        "clf__subsample": uniform(0.6, 0.4),       # 0.6 to 1.0
        "clf__colsample_bytree": uniform(0.5, 0.5),  # 0.5 to 1.0
        "clf__reg_lambda": loguniform(1e-1, 1e1),
    },
}
