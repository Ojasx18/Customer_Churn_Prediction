from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from phase4_explainability import make_test_data


BEST_MODEL_PATH = Path("models/best_model.joblib")
REPORTS_DIR = Path("reports")
SUMMARY_PATH = REPORTS_DIR / "phase5_business_impact_summary.md"
HIGH_RISK_SAMPLE_PATH = REPORTS_DIR / "high_risk_customers_sample.csv"
HIGH_RISK_SEGMENTS_PATH = REPORTS_DIR / "high_risk_customer_segments.csv"
RISK_THRESHOLD = 0.60
RETENTION_SUCCESS_RATE = 0.10


def load_model() -> object:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Best model not found. Run `python src/phase3_modeling.py` first.")
    return joblib.load(BEST_MODEL_PATH)


def score_test_customers(model: object) -> pd.DataFrame:
    X_test, y_test, test_context, _X_train = make_test_data()
    scored = test_context.copy()
    scored["actual_churn"] = y_test
    scored["churn_probability"] = model.predict_proba(X_test)[:, 1]
    scored["predicted_high_risk"] = (scored["churn_probability"] >= RISK_THRESHOLD).astype(int)
    scored["risk_band"] = pd.cut(
        scored["churn_probability"],
        bins=[-0.001, 0.3, 0.6, 1.0],
        labels=["Low", "Medium", "High"],
    )
    return scored


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    high_risk = scored[scored["predicted_high_risk"] == 1]
    segments = []
    for column in ["Contract", "InternetService", "TenureBucket", "TechSupport", "OnlineSecurity"]:
        table = (
            high_risk.groupby(column, observed=True)
            .agg(
                high_risk_customers=("customerID", "count"),
                avg_churn_probability=("churn_probability", "mean"),
                avg_monthly_charge=("MonthlyCharges", "mean"),
                actual_churn_rate=("actual_churn", "mean"),
            )
            .reset_index()
            .rename(columns={column: "segment_value"})
        )
        table.insert(0, "segment", column)
        segments.append(table)
    result = pd.concat(segments, ignore_index=True)
    result["avg_churn_probability"] = result["avg_churn_probability"].round(4)
    result["avg_monthly_charge"] = result["avg_monthly_charge"].round(2)
    result["actual_churn_rate"] = result["actual_churn_rate"].round(4)
    return result.sort_values(["segment", "high_risk_customers"], ascending=[True, False])


def write_outputs(scored: pd.DataFrame, segments: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    high_risk = scored[scored["predicted_high_risk"] == 1].copy()
    sample_columns = [
        "customerID",
        "churn_probability",
        "actual_churn",
        "Contract",
        "tenure",
        "InternetService",
        "MonthlyCharges",
        "TotalServices",
        "TechSupport",
        "OnlineSecurity",
        "PaymentMethod",
    ]
    high_risk.sort_values("churn_probability", ascending=False)[sample_columns].head(25).to_csv(
        HIGH_RISK_SAMPLE_PATH,
        index=False,
    )
    segments.to_csv(HIGH_RISK_SEGMENTS_PATH, index=False)


def write_summary(scored: pd.DataFrame, segments: pd.DataFrame) -> None:
    high_risk = scored[scored["predicted_high_risk"] == 1]
    y_true = scored["actual_churn"]
    y_pred = scored["predicted_high_risk"]

    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    expected_monthly_revenue_at_risk = (scored["churn_probability"] * scored["MonthlyCharges"]).sum()
    expected_annual_revenue_at_risk = expected_monthly_revenue_at_risk * 12

    actual_high_risk_churners = high_risk[high_risk["actual_churn"] == 1]
    actual_high_risk_monthly_revenue = actual_high_risk_churners["MonthlyCharges"].sum()
    potential_preserved_annual_revenue = actual_high_risk_monthly_revenue * 12 * RETENTION_SUCCESS_RATE

    top_segments = segments.sort_values("high_risk_customers", ascending=False).head(10)

    content = f"""# Phase 5 Business Impact Summary

## Objective

Phase 5 translates churn predictions into a business-facing retention workflow. The goal is to show how the model could help a telecom company prioritize customers for outreach before they cancel.

## High-Risk Threshold

Customers are flagged as high risk when predicted churn probability is at least **{RISK_THRESHOLD:.0%}**.

At this threshold:

- Test customers scored: {len(scored):,}
- High-risk customers flagged: {len(high_risk):,}
- Share of test customers flagged: {len(high_risk) / len(scored):.2%}
- Precision among flagged customers: {precision:.2%}
- Recall of actual churners: {recall:.2%}
- F1-score at threshold: {f1:.4f}

## Revenue-at-Risk Estimate

Using monthly charges and model probabilities:

- Expected monthly revenue at risk: ${expected_monthly_revenue_at_risk:,.2f}
- Expected annual revenue at risk: ${expected_annual_revenue_at_risk:,.2f}

Backtest-style simple impact estimate:

- Actual churners inside high-risk group: {len(actual_high_risk_churners):,}
- Monthly revenue from actual churners inside high-risk group: ${actual_high_risk_monthly_revenue:,.2f}
- If retention outreach saves {RETENTION_SUCCESS_RATE:.0%} of that group, estimated annual preserved revenue is **${potential_preserved_annual_revenue:,.2f}**.

This is a simplified estimate for portfolio demonstration. A real deployment would need campaign cost, retention conversion rate, customer lifetime value, and randomized experiment results.

## High-Risk Customer Segments

Top high-risk segment summaries:

{top_segments.to_markdown(index=False)}

## Recommended Retention Strategy

1. Prioritize customers with high churn probability and high monthly charges.
2. Focus first on month-to-month customers with short tenure.
3. Review customers using fiber optic service without tech support or online security.
4. Offer contract upgrade incentives for high-risk month-to-month customers.
5. Use targeted support or service-quality outreach before discounting.
6. Track campaign outcomes so future models can learn from retention actions.

## Files Created

```text
reports/high_risk_customers_sample.csv
reports/high_risk_customer_segments.csv
reports/phase5_business_impact_summary.md
```

## Phase 5 Takeaways

- The model can support a practical retention workflow by ranking customers by churn probability.
- A fixed threshold such as 60% creates an actionable outreach list.
- Business value comes from combining churn probability with monthly revenue, not probability alone.
- The project now connects machine learning output to business decisions.
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    model = load_model()
    scored = score_test_customers(model)
    segments = segment_summary(scored)
    write_outputs(scored, segments)
    write_summary(scored, segments)
    print(f"Phase 5 report written to {SUMMARY_PATH}")
    print(f"High-risk customer sample written to {HIGH_RISK_SAMPLE_PATH}")
    print(f"High-risk segments written to {HIGH_RISK_SEGMENTS_PATH}")


if __name__ == "__main__":
    main()

