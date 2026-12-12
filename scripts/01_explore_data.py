"""
Stage 1 - Selection and data understanding (KDD: Selection, Preprocessing checks).

Profiles the raw IBM Telco file: size, column groups, missing values, class
balance, and how churn varies with each attribute. Exploration only informs
the cleaning rules in src/data.py; it does not choose features, so it cannot
leak test information into the models.

Input : data/raw/Telco_customer_churn.xlsx
Output: reports/tables/data_overview.csv, churn_rate_by_category.csv,
        numeric_summary.csv, data_quality.json
        reports/figures/eda_*.png
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401
from src import config, plots
from src.data import clean, load_raw

COLUMN_GROUPS = {
    "Identifier / location (dropped)": config.ID_LOCATION_COLUMNS,
    "Demographics": ["Gender", "Senior Citizen", "Partner", "Dependents"],
    "Services": ["Phone Service", "Multiple Lines", "Internet Service", "Online Security",
                 "Online Backup", "Device Protection", "Tech Support", "Streaming TV",
                 "Streaming Movies"],
    "Account and billing": ["Tenure Months", "Contract", "Paperless Billing",
                            "Payment Method", "Monthly Charges", "Total Charges"],
    "Churn outcome (target / leakage, dropped)": ["Churn Label"] + config.LEAKAGE_COLUMNS,
}


def profile_columns(raw: pd.DataFrame) -> pd.DataFrame:
    group_of = {c: g for g, cols in COLUMN_GROUPS.items() for c in cols}
    blank = raw.apply(lambda s: s.astype(str).str.strip().eq("").sum())
    return pd.DataFrame({
        "column": raw.columns,
        "group": [group_of.get(c, "?") for c in raw.columns],
        "dtype": raw.dtypes.astype(str).values,
        "missing_or_blank": (raw.isna().sum() + blank).values,
        "unique_values": raw.nunique().values,
        "kept_as_attribute": [c in config.ALL_FEATURES for c in raw.columns],
        "used_by_model": [c in config.FEATURES for c in raw.columns],
        "note": [("left out of the model: near-exact sum of service prices" if c in config.COLLINEAR_EXCLUDED_FEATURES
                  else "left out of the model: demographic; used for the fairness check" if c in config.SENSITIVE_FEATURES
                  else "") for c in raw.columns],
    })


def churn_rate_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in config.ALL_CATEGORICAL_FEATURES:
        g = df.groupby(col)[config.TARGET].agg(["mean", "size"]).reset_index()
        for _, r in g.iterrows():
            rows.append({"feature": col, "category": r[col],
                         "customers": int(r["size"]), "churn_rate": round(r["mean"], 4)})
    return pd.DataFrame(rows)


def plot_class_balance(df: pd.DataFrame) -> None:
    counts = df[config.TARGET].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    labels = ["Stayed", "Churned"]
    colors = [plots.STAYED_COLOR, plots.CHURNED_COLOR]
    ax.barh(labels, counts.values, color=colors, height=0.5)
    for i, v in enumerate(counts.values):
        ax.text(v + 60, i, f"{v:,}  ({v / counts.sum():.1%})", va="center", color=plots.INK)
    ax.set_xlim(0, counts.max() * 1.3)
    ax.set_xlabel("Customers")
    ax.grid(axis="y", visible=False)
    ax.set_title("About 1 in 4 customers churned this quarter")
    plots.save(fig, "eda_class_balance")


def plot_churn_by_category(df: pd.DataFrame) -> None:
    features = ["Contract", "Internet Service", "Payment Method", "Tech Support",
                "Online Security", "Paperless Billing", "Senior Citizen", "Dependents"]
    base = df[config.TARGET].mean()
    fig, axes = plt.subplots(4, 2, figsize=(11, 10))
    for ax, col in zip(axes.ravel(), features):
        rate = df.groupby(col)[config.TARGET].mean().sort_values()
        ax.barh(rate.index.astype(str), rate.values, color=plots.CHURNED_COLOR, height=0.55)
        ax.axvline(base, color=plots.INK_2, linewidth=1)
        for i, v in enumerate(rate.values):
            ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=9, color=plots.INK)
        ax.set_xlim(0, 0.65)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
        ax.set_title(col, fontsize=11)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Churn rate by customer attribute (vertical line = overall rate {base:.1%})",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    plots.save(fig, "eda_churn_rate_by_category")


def plot_numeric(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, col in zip(axes, config.ALL_NUMERIC_FEATURES):
        bins = np.linspace(df[col].min(), df[col].max(), 30)
        for flag, color, label in [(0, plots.STAYED_COLOR, "Stayed"), (1, plots.CHURNED_COLOR, "Churned")]:
            ax.hist(df.loc[df[config.TARGET] == flag, col], bins=bins, density=True,
                    histtype="step", linewidth=2, color=color, label=label)
        ax.set_title(col)
        ax.set_ylabel("Density")
        ax.set_yticks([])
    axes[0].legend(loc="upper right")
    fig.suptitle("Churners are newer customers with higher monthly bills",
                 x=0.01, ha="left", fontsize=13, fontweight="semibold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plots.save(fig, "eda_numeric_distributions")


def plot_tenure_bands(df: pd.DataFrame) -> pd.DataFrame:
    bands = pd.cut(df["Tenure Months"], bins=[-1, 6, 12, 24, 48, 72],
                   labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    by_band = df.groupby(bands, observed=True)[config.TARGET].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ax.plot(by_band.index.astype(str), by_band["mean"], color=plots.CHURNED_COLOR, marker="o",
            markersize=8, markeredgecolor="white", markeredgewidth=2)
    for x, y in zip(by_band.index.astype(str), by_band["mean"]):
        ax.text(x, y + 0.025, f"{y:.0%}", ha="center", color=plots.INK)
    ax.set_ylim(0, 0.65)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Churn rate")
    ax.set_title("Churn is concentrated in the first year")
    plots.save(fig, "eda_churn_by_tenure_band")
    return by_band


def plot_churn_reasons(raw: pd.DataFrame) -> None:
    """Churn Reason is excluded from modelling (leakage), but it explains WHY people left."""
    reasons = raw["Churn Reason"].dropna().value_counts().head(10).sort_values()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(reasons.index, reasons.values, color=plots.CHURNED_COLOR, height=0.55)
    for i, v in enumerate(reasons.values):
        ax.text(v + 3, i, f"{v}", va="center", color=plots.INK, fontsize=9)
    ax.set_xlabel("Churned customers")
    ax.grid(axis="y", visible=False)
    ax.set_title("Top 10 stated churn reasons (context only, not a model input)")
    plots.save(fig, "eda_churn_reasons")


def main() -> None:
    plots.apply_style()
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    df = clean(raw)
    print(f"Raw file: {raw.shape[0]:,} rows x {raw.shape[1]} columns")

    overview = profile_columns(raw)
    overview.to_csv(config.TABLES_DIR / "data_overview.csv", index=False)

    blank_total = int(pd.to_numeric(raw["Total Charges"], errors="coerce").isna().sum())
    quality = {
        "rows": int(raw.shape[0]),
        "columns": int(raw.shape[1]),
        "attributes_kept": len(config.ALL_FEATURES),
        "predictors_used": len(config.FEATURES),
        "numeric_predictors": len(config.NUMERIC_FEATURES),
        "categorical_predictors": len(config.CATEGORICAL_FEATURES),
        "attributes_not_used_by_model": config.EXCLUDED_FEATURES,
        "duplicate_customer_ids": int(raw["CustomerID"].duplicated().sum()),
        "duplicate_rows_on_predictors": int(df[config.FEATURES].duplicated().sum()),
        "duplicate_rows_on_all_attributes": int(df[config.ALL_FEATURES].duplicated().sum()),
        "blank_total_charges": blank_total,
        "blank_total_charges_all_tenure_zero": bool(
            (raw.loc[pd.to_numeric(raw["Total Charges"], errors="coerce").isna(), "Tenure Months"] == 0).all()
        ),
        "missing_churn_reason": int(raw["Churn Reason"].isna().sum()),
        "churned": int(df[config.TARGET].sum()),
        "stayed": int((df[config.TARGET] == 0).sum()),
        "churn_rate": round(float(df[config.TARGET].mean()), 4),
        "corr_tenure_total_charges": round(float(df["Tenure Months"].corr(df["Total Charges"])), 3),
        "corr_monthly_total_charges": round(float(df["Monthly Charges"].corr(df["Total Charges"])), 3),
        "corr_tenure_monthly_charges": round(float(df["Tenure Months"].corr(df["Monthly Charges"])), 3),
    }
    with open(config.TABLES_DIR / "data_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality, f, indent=2)
    print(json.dumps(quality, indent=2))

    churn_rate_table(df).to_csv(config.TABLES_DIR / "churn_rate_by_category.csv", index=False)
    (df.groupby(config.TARGET)[config.ALL_NUMERIC_FEATURES].describe().T.round(2)
       .to_csv(config.TABLES_DIR / "numeric_summary.csv"))

    plot_class_balance(df)
    plot_churn_by_category(df)
    plot_numeric(df)
    plot_tenure_bands(df).to_csv(config.TABLES_DIR / "churn_by_tenure_band.csv")
    plot_churn_reasons(raw)
    print(f"Figures saved to {config.FIGURES_DIR}")


if __name__ == "__main__":
    main()
