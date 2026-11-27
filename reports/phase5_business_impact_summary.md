# Phase 5 Business Impact Summary

## Objective

Phase 5 translates churn predictions into a business-facing retention workflow. The goal is to show how the model could help a telecom company prioritize customers for outreach before they cancel.

## High-Risk Threshold

Customers are flagged as high risk when predicted churn probability is at least **60%**.

At this threshold:

- Test customers scored: 1,409
- High-risk customers flagged: 456
- Share of test customers flagged: 32.36%
- Precision among flagged customers: 56.36%
- Recall of actual churners: 68.72%
- F1-score at threshold: 0.6193

## Revenue-at-Risk Estimate

Using monthly charges and model probabilities:

- Expected monthly revenue at risk: $40,471.57
- Expected annual revenue at risk: $485,658.82

Backtest-style simple impact estimate:

- Actual churners inside high-risk group: 257
- Monthly revenue from actual churners inside high-risk group: $19,265.85
- If retention outreach saves 10% of that group, estimated annual preserved revenue is **$23,119.02**.

This is a simplified estimate for portfolio demonstration. A real deployment would need campaign cost, retention conversion rate, customer lifetime value, and randomized experiment results.

## High-Risk Customer Segments

Top high-risk segment summaries:

| segment         | segment_value   |   high_risk_customers |   avg_churn_probability |   avg_monthly_charge |   actual_churn_rate |
|:----------------|:----------------|----------------------:|------------------------:|---------------------:|--------------------:|
| Contract        | Month-to-month  |                   449 |                  0.7789 |                74.53 |              0.5702 |
| OnlineSecurity  | No              |                   400 |                  0.7869 |                76.01 |              0.585  |
| TechSupport     | No              |                   394 |                  0.7878 |                75.62 |              0.5914 |
| InternetService | Fiber optic     |                   345 |                  0.7937 |                85.89 |              0.5797 |
| TenureBucket    | 0-12            |                   287 |                  0.8105 |                67.28 |              0.6167 |
| InternetService | DSL             |                    96 |                  0.7378 |                44.23 |              0.5312 |
| TenureBucket    | 13-24           |                    80 |                  0.7387 |                84.21 |              0.5375 |
| TenureBucket    | 25-48           |                    66 |                  0.7146 |                91.57 |              0.4545 |
| TechSupport     | Yes             |                    47 |                  0.7287 |                86.88 |              0.383  |
| OnlineSecurity  | Yes             |                    41 |                  0.7291 |                84.69 |              0.4146 |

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
