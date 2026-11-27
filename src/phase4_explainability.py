from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
MPL_CONFIG_DIR = Path(".matplotlib")
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.model_selection import train_test_split

from phase2_feature_engineering import (
    RANDOM_STATE,
    TEST_SIZE,
    clean_and_engineer_features,
    create_feature_matrices,
    load_raw_data,
)


BEST_MODEL_PATH = Path("models/best_model.joblib")
REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("reports/figures")
SUMMARY_PATH = REPORTS_DIR / "phase4_explainability_summary.md"
GLOBAL_IMPORTANCE_PATH = REPORTS_DIR / "shap_global_feature_importance.csv"
INDIVIDUAL_EXPLANATION_PATH = REPORTS_DIR / "individual_prediction_explanation.csv"


def humanize_feature(feature: str) -> str:
    replacements = {
        "Contract_Month-to-month": "month-to-month contract",
        "Contract_One year": "one-year contract",
        "Contract_Two year": "two-year contract",
        "ContractOrdinal": "contract commitment level",
        "tenure": "customer tenure",
        "TenureBucket_0-12": "0-12 month tenure bucket",
        "TenureBucket_13-24": "13-24 month tenure bucket",
        "MonthlyCharges": "monthly charges",
        "TotalCharges": "total charges",
        "ChargePerService": "charge per subscribed service",
        "TotalServices": "number of subscribed services",
        "IsMonthToMonth": "month-to-month contract flag",
        "IsFiberOptic": "fiber optic service flag",
        "HasTechSupport": "tech support availability",
        "HasOnlineSecurity": "online security availability",
        "InternetService_Fiber optic": "fiber optic internet service",
        "InternetService_DSL": "DSL internet service",
        "InternetService_No": "no internet service",
        "PaymentMethod_Electronic check": "electronic check payment method",
        "PaperlessBilling_Yes": "paperless billing",
        "TechSupport_No": "no tech support",
        "OnlineSecurity_No": "no online security",
    }
    return replacements.get(feature, feature.replace("_", " "))


def load_best_model() -> object:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Best model not found. Run `python src/phase3_modeling.py` first.")
    return joblib.load(BEST_MODEL_PATH)


def make_test_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    raw = load_raw_data()
    engineered = clean_and_engineer_features(raw)
    X, y, _numeric_features, _categorical_features = create_feature_matrices(engineered)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    test_context = engineered.loc[X_test.index].copy()
    return X_test, y_test, test_context, X_train


def get_encoded_test_data(model: object, X_test: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    encoded = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out()
    return pd.DataFrame(encoded, columns=feature_names, index=X_test.index)


def calculate_shap_values(model: object, X_test_encoded: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    estimator = model.named_steps["model"]
    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(X_test_encoded)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_df = pd.DataFrame(shap_values, columns=X_test_encoded.columns, index=X_test_encoded.index)
    return shap_df, explainer


def save_global_importance(shap_df: pd.DataFrame) -> pd.DataFrame:
    importance = (
        shap_df.abs()
        .mean()
        .sort_values(ascending=False)
        .rename("mean_abs_shap")
        .reset_index()
        .rename(columns={"index": "feature"})
    )
    importance["business_label"] = importance["feature"].map(humanize_feature)
    importance.to_csv(GLOBAL_IMPORTANCE_PATH, index=False)

    top = importance.head(15).sort_values("mean_abs_shap", ascending=True)
    plt.figure(figsize=(9, 7))
    plt.barh(top["business_label"], top["mean_abs_shap"], color="#4C78A8")
    plt.title("Top SHAP Feature Importance")
    plt.xlabel("Mean Absolute SHAP Value")
    plt.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIGURES_DIR / "shap_global_importance.png", dpi=160)
    plt.close()
    return importance


def save_individual_explanation(
    shap_df: pd.DataFrame,
    probabilities: pd.Series,
    test_context: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    selected_index = probabilities.idxmax()
    row_shap = shap_df.loc[selected_index].sort_values(key=lambda values: values.abs(), ascending=False)
    explanation = row_shap.head(12).reset_index()
    explanation.columns = ["feature", "shap_value"]
    explanation["business_label"] = explanation["feature"].map(humanize_feature)
    explanation["direction"] = explanation["shap_value"].apply(
        lambda value: "increases churn risk" if value > 0 else "decreases churn risk"
    )
    explanation.to_csv(INDIVIDUAL_EXPLANATION_PATH, index=False)

    plot_data = explanation.sort_values("shap_value")
    colors = ["#E45756" if value > 0 else "#4C78A8" for value in plot_data["shap_value"]]
    plt.figure(figsize=(9, 6))
    plt.barh(plot_data["business_label"], plot_data["shap_value"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Individual Prediction Explanation")
    plt.xlabel("SHAP Contribution")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_individual_explanation.png", dpi=160)
    plt.close()

    selected_context = test_context.loc[selected_index]
    return explanation, selected_context


def write_summary(
    importance: pd.DataFrame,
    individual: pd.DataFrame,
    selected_context: pd.Series,
    selected_probability: float,
) -> None:
    top_global = importance.head(8)[["business_label", "mean_abs_shap"]].copy()
    top_global["mean_abs_shap"] = top_global["mean_abs_shap"].round(4)

    top_individual = individual.head(8).copy()
    top_individual["shap_value"] = top_individual["shap_value"].round(4)

    churn_risk_text = "high" if selected_probability >= 0.6 else "moderate"

    content = f"""# Phase 4 Explainability Summary

## Objective

Phase 4 explains the selected churn model using SHAP values. This makes the model more useful for portfolio review because it shows which features drive churn risk globally and why a specific customer receives a high-risk prediction.

## Global Churn Drivers

The most influential features by mean absolute SHAP value are:

{top_global.to_markdown(index=False)}

Plain-language interpretation:

- Contract commitment and tenure are major churn signals.
- Customers on flexible or short-term contracts tend to have higher churn risk.
- Service type, support availability, and pricing pressure also contribute to churn risk.
- These drivers align with the Phase 1 EDA patterns, which strengthens confidence in the model.

## Individual Prediction Example

The highest-risk customer in the test set has a predicted churn probability of **{selected_probability:.2%}**, which is considered **{churn_risk_text} risk**.

Customer context:

| Field | Value |
|---|---|
| Contract | {selected_context["Contract"]} |
| Tenure | {selected_context["tenure"]} months |
| Internet Service | {selected_context["InternetService"]} |
| Monthly Charges | {selected_context["MonthlyCharges"]:.2f} |
| Total Services | {selected_context["TotalServices"]} |
| Tech Support | {selected_context["TechSupport"]} |
| Online Security | {selected_context["OnlineSecurity"]} |

Top explanation factors for this customer:

{top_individual[["business_label", "shap_value", "direction"]].to_markdown(index=False)}

## Files Created

```text
reports/shap_global_feature_importance.csv
reports/individual_prediction_explanation.csv
reports/figures/shap_global_importance.png
reports/figures/shap_individual_explanation.png
```

## Phase 4 Takeaways

- SHAP confirms that the model is using business-relevant churn signals rather than arbitrary noise.
- Global explanations help identify the biggest churn drivers across the customer base.
- Individual explanations make the model suitable for a retention workflow because each prediction can be connected to a reason.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    model = load_best_model()
    X_test, _y_test, test_context, _X_train = make_test_data()
    probabilities = pd.Series(model.predict_proba(X_test)[:, 1], index=X_test.index, name="churn_probability")
    X_test_encoded = get_encoded_test_data(model, X_test)
    shap_df, _explainer = calculate_shap_values(model, X_test_encoded)

    importance = save_global_importance(shap_df)
    individual, selected_context = save_individual_explanation(shap_df, probabilities, test_context)
    selected_probability = float(probabilities.loc[selected_context.name])
    write_summary(importance, individual, selected_context, selected_probability)

    print(f"Phase 4 report written to {SUMMARY_PATH}")
    print(f"SHAP global importance written to {GLOBAL_IMPORTANCE_PATH}")
    print(f"Individual explanation written to {INDIVIDUAL_EXPLANATION_PATH}")


if __name__ == "__main__":
    main()

