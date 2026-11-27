# Phase 3 Modeling Summary

## Objective

Phase 3 compares a transparent baseline model against a stronger gradient-boosted model while testing two imbalance strategies: class weights and SMOTE.

## Why Accuracy Alone Is Misleading

Only about one quarter of customers churn in this dataset. A model can achieve acceptable accuracy by mostly predicting "No churn", but that would fail the business goal of identifying at-risk customers. This is why the comparison emphasizes precision, recall, F1-score, and ROC-AUC.

## Model Comparison

| model                               |   accuracy |   precision |   recall |     f1 |   roc_auc |   cv_best_f1 | best_params                                                                                                                                |
|:------------------------------------|-----------:|------------:|---------:|-------:|----------:|-------------:|:-------------------------------------------------------------------------------------------------------------------------------------------|
| XGBoost + Class Weight              |     0.7566 |      0.5277 |   0.7888 | 0.6324 |    0.8429 |       0.6382 | {"model__colsample_bytree": 0.9, "model__learning_rate": 0.05, "model__max_depth": 4, "model__n_estimators": 220, "model__subsample": 0.9} |
| Logistic Regression + SMOTE         |     0.7374 |      0.5034 |   0.7914 | 0.6154 |    0.8396 |       0.63   | {"model__C": 1.0}                                                                                                                          |
| XGBoost + SMOTE                     |     0.7736 |      0.5604 |   0.6818 | 0.6152 |    0.8435 |       0.6344 | {"model__colsample_bytree": 0.9, "model__learning_rate": 0.05, "model__max_depth": 3, "model__n_estimators": 120, "model__subsample": 0.9} |
| Logistic Regression + Class Weights |     0.7346 |      0.5    |   0.7834 | 0.6104 |    0.8412 |       0.6292 | {"model__C": 0.1}                                                                                                                          |

## Selected Best Model

The selected model is **XGBoost + Class Weight** because it produced the strongest F1-score, with ROC-AUC used as a secondary ranking signal.

Best model test metrics:

- Accuracy: 0.7566
- Precision: 0.5277
- Recall: 0.7888
- F1-score: 0.6324
- ROC-AUC: 0.8429

## Files Created

```text
models/best_model.joblib
models/model_metadata.json
reports/model_comparison.csv
reports/figures/roc_curve_comparison.png
reports/figures/confusion_matrix_best_model.png
```

## Phase 3 Takeaways

- Logistic Regression provides a useful baseline because it is easier to interpret.
- XGBoost is included as the stronger non-linear model because churn behavior can depend on interactions between contract type, tenure, services, and charges.
- Class weights and SMOTE are both tested instead of assuming one imbalance strategy is best.
- The saved best model will be used for SHAP explainability and the Streamlit app.
