from __future__ import annotations

import os
from pathlib import Path

MPL_CONFIG_DIR = Path(".matplotlib")
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


RAW_DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
REPORT_PATH = Path("reports/phase1_eda_summary.md")
FIGURES_DIR = Path("reports/figures")


def load_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_dataset.py` first."
        )
    return pd.read_csv(path)


def clean_for_eda(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["ChurnBinary"] = cleaned["Churn"].map({"No": 0, "Yes": 1})
    cleaned["SeniorCitizenLabel"] = cleaned["SeniorCitizen"].map({0: "No", 1: "Yes"})

    cleaned["TenureBucket"] = pd.cut(
        cleaned["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=["0-12", "13-24", "25-48", "49-60", "61-72"],
    )

    cleaned["MonthlyChargeGroup"] = pd.qcut(
        cleaned["MonthlyCharges"],
        q=4,
        labels=["Low", "Medium", "High", "Very High"],
    )
    return cleaned


def churn_rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    table = (
        df.groupby(column, observed=True)
        .agg(
            customers=("customerID", "count"),
            churned=("ChurnBinary", "sum"),
            churn_rate=("ChurnBinary", "mean"),
            avg_monthly_charge=("MonthlyCharges", "mean"),
        )
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )
    table["churn_rate"] = table["churn_rate"].round(4)
    table["avg_monthly_charge"] = table["avg_monthly_charge"].round(2)
    return table


def save_bar_chart(df: pd.DataFrame, x: str, y: str, title: str, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9, 5))
    sns.barplot(data=df, x=x, y=y, color="#4C78A8")
    plt.title(title)
    plt.ylabel("Churn Rate")
    plt.xlabel(x)
    plt.xticks(rotation=25, ha="right")
    plt.ylim(0, max(0.75, float(df[y].max()) + 0.08))
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=160)
    plt.close()


def save_distribution_chart(df: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="Churn", color="#72B7B2")
    plt.title("Churn Class Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Customer Count")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "churn_class_distribution.png", dpi=160)
    plt.close()


def table_to_markdown(table: pd.DataFrame) -> str:
    return table.to_markdown(index=False)


def write_summary(df: pd.DataFrame) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    helper_columns = ["ChurnBinary", "SeniorCitizenLabel", "TenureBucket", "MonthlyChargeGroup"]
    raw_column_count = df.shape[1] - sum(column in df.columns for column in helper_columns)
    churn_counts = df["Churn"].value_counts()
    churn_rate = df["ChurnBinary"].mean()
    missing_values = df.isna().sum().sort_values(ascending=False)
    missing_values = missing_values[missing_values > 0]

    contract_table = churn_rate_table(df, "Contract")
    tenure_table = churn_rate_table(df, "TenureBucket")
    monthly_table = churn_rate_table(df, "MonthlyChargeGroup")
    internet_table = churn_rate_table(df, "InternetService")

    content = f"""# Phase 1 EDA Summary

## Dataset Overview

- Rows: {df.shape[0]:,}
- Raw columns: {raw_column_count}
- EDA helper columns added: {", ".join(f"`{column}`" for column in helper_columns if column in df.columns)}
- Target column: `Churn`
- Churned customers: {int(churn_counts.get("Yes", 0)):,}
- Non-churned customers: {int(churn_counts.get("No", 0)):,}
- Overall churn rate: {churn_rate:.2%}

## Data Quality Notes

The main cleaning issue in this dataset is `TotalCharges`, which is stored as text in the raw CSV. It is converted to numeric using `errors="coerce"`, which reveals missing values for customers with zero tenure.

Missing values after cleaning:

{table_to_markdown(missing_values.rename("missing_count").reset_index().rename(columns={"index": "column"}))}

## Class Imbalance

The dataset is imbalanced because most customers did not churn. This means accuracy alone can be misleading. Later modeling phases should compare precision, recall, F1-score, ROC-AUC, and confusion matrix results.

## Churn by Contract Type

{table_to_markdown(contract_table)}

## Churn by Tenure Bucket

{table_to_markdown(tenure_table)}

## Churn by Monthly Charge Group

{table_to_markdown(monthly_table)}

## Churn by Internet Service

{table_to_markdown(internet_table)}

## Phase 1 Takeaways

- Churn is a minority class, so later models must handle class imbalance.
- Contract type is expected to be one of the strongest churn signals.
- Lower-tenure customers usually require special attention in churn analysis.
- Monthly charges and service type should be explored carefully because they can indicate pricing pressure or service dissatisfaction.
- `TotalCharges` needs numeric conversion before modeling.
"""
    REPORT_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    sns.set_theme(style="whitegrid")
    df = load_data()
    cleaned = clean_for_eda(df)

    write_summary(cleaned)
    save_distribution_chart(cleaned)

    charts = [
        ("Contract", "churn_by_contract.png", "Churn Rate by Contract Type"),
        ("TenureBucket", "churn_by_tenure_bucket.png", "Churn Rate by Tenure Bucket"),
        ("MonthlyChargeGroup", "churn_by_monthly_charge_group.png", "Churn Rate by Monthly Charge Group"),
        ("InternetService", "churn_by_internet_service.png", "Churn Rate by Internet Service"),
    ]

    for column, filename, title in charts:
        table = churn_rate_table(cleaned, column)
        save_bar_chart(table, column, "churn_rate", title, filename)

    print(f"Phase 1 report written to {REPORT_PATH}")
    print(f"Figures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
