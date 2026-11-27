# Phase 2 Feature Engineering Summary

## Objective

Phase 2 turns the cleaned Telco churn dataset into model-ready feature matrices while preserving a clear explanation of each feature decision.

## Train/Test Split

- Split strategy: stratified train/test split
- Test size: 20%
- Random state: 42
- Training rows: 5,634
- Test rows: 1,409

## Target Distribution

Original target distribution:

|   ChurnBinary |   share |
|--------------:|--------:|
|             0 |  0.7346 |
|             1 |  0.2654 |

Training target distribution:

|   ChurnBinary | label    |   count |   share |
|--------------:|:---------|--------:|--------:|
|             0 | No churn |    4139 |  0.7346 |
|             1 | Churn    |    1495 |  0.2654 |

Test target distribution:

|   ChurnBinary | label    |   count |   share |
|--------------:|:---------|--------:|--------:|
|             0 | No churn |    1035 |  0.7346 |
|             1 | Churn    |     374 |  0.2654 |

## Engineered Features

The following engineered features were added:

| Feature | Reason |
|---|---|
| `TenureBucket` | Converts customer tenure into interpretable lifecycle stages. |
| `ContractOrdinal` | Preserves the ordered commitment level from month-to-month to two-year contracts. |
| `TotalServices` | Counts how many services a customer uses, giving a compact service-depth signal. |
| `ChargePerService` | Measures pricing pressure relative to the number of subscribed services. |
| `IsMonthToMonth` | Flags the contract group with the highest Phase 1 churn rate. |
| `IsFiberOptic` | Flags a service type with high observed churn in Phase 1. |
| `HasTechSupport` | Captures support availability as a potential churn reducer. |
| `HasOnlineSecurity` | Captures security-service availability as a potential churn reducer. |

Engineered feature columns:

| 0                 |
|:------------------|
| TenureBucket      |
| ContractOrdinal   |
| TotalServices     |
| ChargePerService  |
| IsMonthToMonth    |
| IsFiberOptic      |
| HasTechSupport    |
| HasOnlineSecurity |

## Encoding Strategy

Numerical features are scaled using `StandardScaler`.

Categorical features are encoded using `OneHotEncoder(handle_unknown="ignore")`.

Ordinal logic is kept explicitly for `ContractOrdinal`, because contract type has a meaningful order:

```text
Month-to-month -> 0
One year       -> 1
Two year       -> 2
```

Numeric features used:

| 0                 |
|:------------------|
| SeniorCitizen     |
| tenure            |
| MonthlyCharges    |
| TotalCharges      |
| ContractOrdinal   |
| TotalServices     |
| ChargePerService  |
| IsMonthToMonth    |
| IsFiberOptic      |
| HasTechSupport    |
| HasOnlineSecurity |

Categorical features used:

| 0                |
|:-----------------|
| gender           |
| Partner          |
| Dependents       |
| PhoneService     |
| MultipleLines    |
| InternetService  |
| OnlineSecurity   |
| OnlineBackup     |
| DeviceProtection |
| TechSupport      |
| StreamingTV      |
| StreamingMovies  |
| Contract         |
| PaperlessBilling |
| PaymentMethod    |
| TenureBucket     |

## Encoded Feature Matrix

- Raw feature columns before encoding: 27
- Encoded training columns after preprocessing: 57
- Encoded training rows: 5,634
- Encoded test rows: 1,409

## Class Imbalance Handling

Two imbalance strategies are prepared for Phase 3 modeling.

### Strategy A - Class Weights

Class weights calculated from the training data:

|          |   class_weight |
|:---------|---------------:|
| No churn |         0.6806 |
| Churn    |         1.8843 |

This keeps the original dataset size but tells compatible models to penalize minority-class mistakes more heavily.

### Strategy B - SMOTE

SMOTE creates synthetic minority-class training examples after encoding.

SMOTE output distribution:

|   ChurnBinary | label    |   count |   share |
|--------------:|:---------|--------:|--------:|
|             0 | No churn |    4139 |     0.5 |
|             1 | Churn    |    4139 |     0.5 |

- Encoded training rows before SMOTE: 5,634
- Encoded training rows after SMOTE: 8,278

SMOTE is applied only to the training set. The test set remains untouched to preserve a realistic evaluation.

## Files Created

```text
data/processed/telco_churn_clean_engineered.csv
data/processed/X_train_encoded.csv
data/processed/X_test_encoded.csv
data/processed/y_train.csv
data/processed/y_test.csv
data/processed/X_train_smote.csv
data/processed/y_train_smote.csv
```

## Phase 2 Takeaways

- The raw dataset is now converted into reproducible model-ready train/test files.
- Feature engineering captures lifecycle stage, service depth, contract risk, support availability, and pricing pressure.
- Both class weights and SMOTE are prepared so Phase 3 can compare imbalance strategies instead of assuming one is best.
- The test set is kept separate and imbalanced, which is important for honest model evaluation.
