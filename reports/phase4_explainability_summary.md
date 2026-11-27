# Phase 4 Explainability Summary

## Objective

Phase 4 explains the selected churn model using SHAP values. This makes the model more useful for portfolio review because it shows which features drive churn risk globally and why a specific customer receives a high-risk prediction.

## Global Churn Drivers

The most influential features by mean absolute SHAP value are:

| business_label                  |   mean_abs_shap |
|:--------------------------------|----------------:|
| contract commitment level       |          0.7844 |
| customer tenure                 |          0.4668 |
| monthly charges                 |          0.2431 |
| fiber optic service flag        |          0.2127 |
| no online security              |          0.2092 |
| total charges                   |          0.1729 |
| electronic check payment method |          0.1701 |
| no tech support                 |          0.1498 |

Plain-language interpretation:

- Contract commitment and tenure are major churn signals.
- Customers on flexible or short-term contracts tend to have higher churn risk.
- Service type, support availability, and pricing pressure also contribute to churn risk.
- These drivers align with the Phase 1 EDA patterns, which strengthens confidence in the model.

## Individual Prediction Example

The highest-risk customer in the test set has a predicted churn probability of **97.30%**, which is considered **high risk**.

Customer context:

| Field | Value |
|---|---|
| Contract | Month-to-month |
| Tenure | 1 months |
| Internet Service | Fiber optic |
| Monthly Charges | 95.10 |
| Total Services | 4 |
| Tech Support | No |
| Online Security | No |

Top explanation factors for this customer:

| business_label            |   shap_value | direction            |
|:--------------------------|-------------:|:---------------------|
| customer tenure           |       0.88   | increases churn risk |
| contract commitment level |       0.6126 | increases churn risk |
| monthly charges           |       0.2854 | increases churn risk |
| total charges             |       0.257  | increases churn risk |
| fiber optic service flag  |       0.2035 | increases churn risk |
| MultipleLines No          |       0.1804 | increases churn risk |
| no tech support           |       0.1673 | increases churn risk |
| SeniorCitizen             |       0.1552 | increases churn risk |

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
