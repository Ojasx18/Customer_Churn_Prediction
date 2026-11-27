# Customer Churn Prediction

Recruiter-facing machine learning project for predicting customer churn using the Telco Customer Churn dataset.

This project is designed to demonstrate strong data science fundamentals: data cleaning, exploratory analysis, feature engineering, model comparison, explainability, and business framing. The goal is not only to build a classifier, but to explain why customers are likely to churn and how a business could use those predictions for retention.

---

## Problem Statement

Telecom companies lose recurring revenue when customers cancel their services. Customer churn prediction helps identify customers who are likely to leave before they actually cancel, giving the business a chance to take retention action.

In this project, the objective is to build a binary classification system that predicts whether a customer will churn based on demographics, account information, subscribed services, contract details, tenure, and charges.

The project also focuses on model explainability. A useful churn model should not only say that a customer is high risk; it should also explain the main drivers behind that prediction, such as contract type, tenure, monthly charges, service usage, or support-related features.

---

## Dataset

Dataset used:

```text
Telco Customer Churn dataset
Source: IBM / Kaggle
Rows: 7,043
Columns: 21
Target: Churn
```

The dataset includes:

- Customer demographics
- Account information
- Services subscribed
- Contract and billing details
- Monthly and total charges
- Churn label

The raw dataset is stored at:

```text
data/raw/Telco-Customer-Churn.csv
```

---

## Project Goals

1. Predict whether a customer will churn.
2. Explain why the model predicts churn for a given customer.
3. Compare baseline and advanced models using appropriate classification metrics.
4. Translate model results into business recommendations.
5. Package the project as a clean portfolio-ready repository.

---

## Notebook

A recruiter-friendly notebook walkthrough is included here:

```text
notebooks/Customer_Churn_Prediction_End_to_End.ipynb
```

The notebook summarizes the full workflow from problem statement to EDA, feature engineering, model comparison, SHAP explainability, business impact, and Streamlit app handoff.

---

## Why Accuracy Alone Is Not Enough

The dataset is imbalanced: most customers do not churn. If a model predicts "No churn" for most customers, it may get reasonable accuracy while still failing to identify the customers the business cares about most.

For this reason, the project will compare models using:

- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

Recall and F1-score are especially important because missing high-risk churn customers can reduce the value of the model.

---

## Project Phases

### Phase 1 - Data Exploration and Cleaning

Status: Complete and ready for review

This phase covers:

- Loading the Telco churn dataset
- Checking dataset shape, column types, and missing values
- Converting `TotalCharges` into a numeric column
- Checking churn class imbalance
- Exploring churn rate by contract type, tenure, monthly charges, and service type
- Creating EDA charts for portfolio presentation

Main file:

```text
src/phase1_eda.py
```

Outputs:

```text
reports/phase1_eda_summary.md
reports/figures/
```

### Phase 2 - Feature Engineering

Status: Complete and ready for review

This phase covers:

- Encode categorical variables
- Create tenure buckets
- Create total services subscribed
- Create charge-per-service ratio
- Compare class weights and SMOTE

Main file:

```text
src/phase2_feature_engineering.py
```

Outputs:

```text
data/processed/
reports/phase2_feature_engineering_summary.md
```

### Phase 3 - Modeling

Status: Complete and ready for review

This phase covers:

- Logistic Regression baseline
- XGBoost or LightGBM main model
- Stratified train/test split
- Cross-validation
- Hyperparameter tuning
- Model comparison

Main file:

```text
src/phase3_modeling.py
```

Outputs:

```text
models/best_model.joblib
reports/model_comparison.csv
reports/phase3_modeling_summary.md
reports/figures/roc_curve_comparison.png
reports/figures/confusion_matrix_best_model.png
```

### Phase 4 - Explainability

Status: Complete and ready for review

This phase covers:

- SHAP global feature importance
- SHAP individual prediction explanations
- Plain-language churn drivers

Main file:

```text
src/phase4_explainability.py
```

Outputs:

```text
reports/phase4_explainability_summary.md
reports/shap_global_feature_importance.csv
reports/individual_prediction_explanation.csv
reports/figures/shap_global_importance.png
reports/figures/shap_individual_explanation.png
```

### Phase 5 - Business Framing

Status: Complete and ready for review

This phase covers:

- Retention recommendation framework
- High-risk customer flagging
- Simple revenue impact estimate using monthly charges

Main file:

```text
src/phase5_business_framing.py
```

Outputs:

```text
reports/phase5_business_impact_summary.md
reports/high_risk_customers_sample.csv
reports/high_risk_customer_segments.csv
```

### Phase 6 - Streamlit App

Status: Complete and ready for local demo

- Customer input form
- Churn probability output
- SHAP explanation
- Plain-language reasoning
- Minimal recruiter-friendly UI

Main file:

```text
app.py
```

Run:

```bash
streamlit run app.py
```

---

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- XGBoost
- SHAP
- Streamlit
- matplotlib
- seaborn
- plotly

---

## Repository Structure

```text
Customer-Churn-Prediction/
+-- README.md
+-- app.py
+-- requirements.txt
+-- data/
|   +-- raw/
|   |   +-- Telco-Customer-Churn.csv
|   |   +-- README.md
|   +-- processed/
+-- reports/
|   +-- figures/
|   +-- phase1_eda_summary.md
|   +-- phase2_feature_engineering_summary.md
|   +-- phase3_modeling_summary.md
|   +-- phase4_explainability_summary.md
|   +-- phase5_business_impact_summary.md
+-- scripts/
|   +-- download_dataset.py
+-- src/
|   +-- phase1_eda.py
|   +-- phase2_feature_engineering.py
|   +-- phase3_modeling.py
|   +-- phase4_explainability.py
|   +-- phase5_business_framing.py
+-- notebooks/
|   +-- Customer_Churn_Prediction_End_to_End.ipynb
```

---

## How to Run the Full Project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project phases in order:

```bash
python src/phase1_eda.py
python src/phase2_feature_engineering.py
python src/phase3_modeling.py
python src/phase4_explainability.py
python src/phase5_business_framing.py
```

Launch the Streamlit app:

```bash
streamlit run app.py
```

The full workflow creates:

- EDA summary report
- Processed train/test datasets
- Engineered features
- Model comparison table
- Trained best model
- ROC curve and confusion matrix
- SHAP global and individual explanations
- Business-impact report
- High-risk customer samples and segments

The recruiter-facing notebook can also be opened directly:

```text
notebooks/Customer_Churn_Prediction_End_to_End.ipynb
```

---

## Current Status

All six planned phases have been created. The project now includes data exploration, feature engineering, model comparison, SHAP explainability, business framing, and a Streamlit app.
