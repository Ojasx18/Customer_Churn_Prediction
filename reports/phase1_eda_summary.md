# Phase 1 EDA Summary

## Dataset Overview

- Rows: 7,043
- Raw columns: 21
- EDA helper columns added: `ChurnBinary`, `SeniorCitizenLabel`, `TenureBucket`, `MonthlyChargeGroup`
- Target column: `Churn`
- Churned customers: 1,869
- Non-churned customers: 5,174
- Overall churn rate: 26.54%

## Data Quality Notes

The main cleaning issue in this dataset is `TotalCharges`, which is stored as text in the raw CSV. It is converted to numeric using `errors="coerce"`, which reveals missing values for customers with zero tenure.

Missing values after cleaning:

| column       |   missing_count |
|:-------------|----------------:|
| TotalCharges |              11 |

## Class Imbalance

The dataset is imbalanced because most customers did not churn. This means accuracy alone can be misleading. Later modeling phases should compare precision, recall, F1-score, ROC-AUC, and confusion matrix results.

## Churn by Contract Type

| Contract       |   customers |   churned |   churn_rate |   avg_monthly_charge |
|:---------------|------------:|----------:|-------------:|---------------------:|
| Month-to-month |        3875 |      1655 |       0.4271 |                66.4  |
| One year       |        1473 |       166 |       0.1127 |                65.05 |
| Two year       |        1695 |        48 |       0.0283 |                60.77 |

## Churn by Tenure Bucket

| TenureBucket   |   customers |   churned |   churn_rate |   avg_monthly_charge |
|:---------------|------------:|----------:|-------------:|---------------------:|
| 0-12           |        2186 |      1037 |       0.4744 |                56.1  |
| 13-24          |        1024 |       294 |       0.2871 |                61.36 |
| 25-48          |        1594 |       325 |       0.2039 |                65.93 |
| 49-60          |         832 |       120 |       0.1442 |                70.55 |
| 61-72          |        1407 |        93 |       0.0661 |                75.95 |

## Churn by Monthly Charge Group

| MonthlyChargeGroup   |   customers |   churned |   churn_rate |   avg_monthly_charge |
|:---------------------|------------:|----------:|-------------:|---------------------:|
| High                 |        1757 |       659 |       0.3751 |                80.33 |
| Very High            |        1758 |       578 |       0.3288 |               100.9  |
| Medium               |        1766 |       434 |       0.2458 |                55.73 |
| Low                  |        1762 |       198 |       0.1124 |                22.23 |

## Churn by Internet Service

| InternetService   |   customers |   churned |   churn_rate |   avg_monthly_charge |
|:------------------|------------:|----------:|-------------:|---------------------:|
| Fiber optic       |        3096 |      1297 |       0.4189 |                91.5  |
| DSL               |        2421 |       459 |       0.1896 |                58.1  |
| No                |        1526 |       113 |       0.074  |                21.08 |

## Phase 1 Takeaways

- Churn is a minority class, so later models must handle class imbalance.
- Contract type is expected to be one of the strongest churn signals.
- Lower-tenure customers usually require special attention in churn analysis.
- Monthly charges and service type should be explored carefully because they can indicate pricing pressure or service dissatisfaction.
- `TotalCharges` needs numeric conversion before modeling.
