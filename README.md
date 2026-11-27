# Customer Churn Prediction | End-to-End Machine Learning Project

Score a telecom account for cancellation risk, explain its score, and use the result to prioritize retention outreach.

Customer churn occurs when a customer stops using a company's service. For a telecom provider, a cancellation ends a recurring payment, while contacting every subscriber consumes support time and incentive budget. This project uses historical account records to learn which combinations of contract terms, tenure, billing, and subscribed services are associated with churn. It compares logistic regression and gradient-boosted trees under two approaches to class imbalance. The selected XGBoost model identified **295 of 374 churners** at the evaluation cutoff. A local Streamlit application lets a reviewer enter a customer profile, inspect the estimated probability, and see which features raised or lowered the score. A separate analysis shows how changing the outreach cutoff affects workload and potential revenue exposure.

[Problem and objectives](#problem-and-objectives) · [Dataset](#dataset) · [Workflow](#workflow) · [Model performance](#model-performance) · [Explainability](#explainability) · [Business impact](#business-impact) · [Run locally](#run-locally) · [Application guide](#application-guide) · [Repository guide](#repository-guide) · [Limitations and next steps](#limitations-and-next-steps)

## Problem and objectives

**Business objective.** Identify customers worth contacting before they leave. Price concerns, service issues, and changing needs are possible reasons to cancel. The historical label records whether a customer left. It does not establish their reason. Reviewing accounts manually makes it difficult to weigh several signals consistently across thousands of subscribers.

**Technical objective.** Learn a binary classifier from demographic, account, billing, and service attributes. The target is `Churn` (`Yes` = 1, `No` = 0). The pipeline estimates a positive-class probability. The evaluation converts it to a class, while the application translates it into an outreach risk band.

The project investigates churn patterns, tests whether engineered features and tuned classifiers can support risk ranking, compares two imbalance treatments, and explains individual scores in terms a retention team can review.

## Dataset

The included IBM Telco Customer Churn CSV has **7,043 customer records and 21 columns**. Removing the identifier and target leaves 19 raw predictors. There are 1,869 churners (26.54%) and 5,174 customers who stayed (73.46%). Each historical row pairs predictors with a known outcome for supervised learning. [Included data](data/raw/Telco-Customer-Churn.csv) · [Original IBM CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)

| Fields | What they describe | Role in the analysis |
|---|---|---|
| `Contract`, `tenure` | Commitment period and months as a customer | Compare new subscribers with established accounts and flexible contracts with longer terms |
| `MonthlyCharges`, `TotalCharges` | Current bill and cumulative charges | Capture price and billing history |
| `InternetService`, `PhoneService`, `MultipleLines` | Connectivity and phone subscriptions | Compare service mixes |
| `TechSupport`, `OnlineSecurity`, backup, protection, and streaming fields | Optional services | Measure service adoption and support coverage |
| `PaymentMethod`, `PaperlessBilling` | How the customer pays and receives bills | Compare billing profiles |
| `gender`, `SeniorCitizen`, `Partner`, `Dependents` | Demographic and household attributes | Provide customer context alongside account features |
| `customerID`, `Churn` | Account identifier and observed outcome | The identifier is excluded from predictors. The outcome supplies the training label. |

## Workflow

~~~mermaid
flowchart TD
    D["Raw customer records"] --> E["EDA and cohort charts"]
    D --> F["Row-level cleaning and feature engineering"]
    F --> S["Stratified 80/20 split"]
    S --> T["Training folds"]
    S --> H["Test accounts"]
    T --> C["Fold-fitted preprocessing and classifier search"]
    C --> R["Compare tuned candidates"]
    H --> R
    R --> M["Save selected pipeline"]
    M --> X["SHAP reports"]
    M --> B["Retention analysis"]
    M --> A["Interactive scoring"]
~~~

1. **Inspect the records.** Load the CSV with pandas, examine types and class counts, and convert `TotalCharges` from text. Conversion reveals 11 blank values, all for customers with zero tenure. The modeling code fills those balances with zero.
2. **Compare cohorts.** Month-to-month customers churned at 42.71%, compared with 11.27% on one-year and 2.83% on two-year contracts. Churn fell from 47.44% at 0–12 months to 6.61% at 61–72 months. Fiber-optic accounts had a 41.89% churn rate. The second-highest monthly-charge quartile churned more often than the highest (37.51% vs. 32.88%), so a simple “higher bill means higher risk” rule misses part of the pattern. [EDA report](reports/phase1_eda_summary.md)
3. **Engineer eight features.** Five tenure buckets represent lifecycle stages. An ordinal contract feature maps month-to-month, one-year, and two-year contracts to 0, 1, and 2. `TotalServices` counts “Yes” across eight phone and add-on fields. `ChargePerService` divides the monthly bill by that count, using a minimum denominator of one. Four indicators capture month-to-month terms, fiber optic, tech support, and online security.
4. **Split and preprocess.** Stratification with seed 42 yields 5,634 training and 1,409 test records. A column transformer scales 11 numeric features and one-hot encodes 16 categorical features, ignoring unseen categories. The fitted training representation has 57 columns. Phase 2 exports processed matrices for inspection. Phase 3 rebuilds its pipelines from raw records so encoding and scaling are fitted inside each training fold. [Feature engineering report](reports/phase2_feature_engineering_summary.md)
5. **Train and tune.** Logistic regression provides a linear baseline. XGBoost can capture interactions such as a high bill early in a contract. Each is trained with either class weighting or SMOTE. Weighting gives churn examples greater influence on the loss. SMOTE synthesizes minority examples after encoding within training folds. A shuffled three-fold stratified grid search maximizes F1, varying logistic regularization or tree count, depth, and learning rate. The selected XGBoost configuration uses 220 trees, depth 4, learning rate 0.05, and row and column sampling fractions of 0.9.
6. **Evaluate and select.** Score all four tuned pipelines on the same test accounts. Rank by F1, using ROC-AUC to break ties, then save the winning preprocessing and model pipeline together.
7. **Explain predictions.** Calculate tree SHAP contributions for encoded test features, aggregate them for the global ranking, and inspect the highest-scoring individual account.
8. **Frame the retention decision.** Apply a 60% high-risk threshold, summarize flagged segments, and estimate monthly revenue exposure from probability and monthly charges.
9. **Score a new profile.** Streamlit applies the same feature-engineering code and saved preprocessing, then displays risk, contributing factors, and a suggested action.

<details>
<summary>Explore the EDA figures</summary>

![Counts of customers who stayed and churned](reports/figures/churn_class_distribution.png)

![Observed churn rate by contract term](reports/figures/churn_by_contract.png)

![Observed churn rate across five tenure buckets](reports/figures/churn_by_tenure_bucket.png)

[Monthly-charge quartiles](reports/figures/churn_by_monthly_charge_group.png) · [Internet service types](reports/figures/churn_by_internet_service.png)

</details>

## Model performance

The repository reports the following test results at a **0.50 classification cutoff**. ROC-AUC uses the continuous scores across cutoffs. [Full comparison and tuning parameters](reports/model_comparison.csv)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **XGBoost + class weight** | 0.7566 | 0.5277 | 0.7888 | **0.6324** | 0.8429 |
| Logistic regression + SMOTE | 0.7374 | 0.5034 | **0.7914** | 0.6154 | 0.8396 |
| XGBoost + SMOTE | **0.7736** | **0.5604** | 0.6818 | 0.6152 | **0.8435** |
| Logistic regression + class weights | 0.7346 | 0.5000 | 0.7834 | 0.6104 | 0.8412 |

**Reading the results.** Accuracy measures the share of all correct decisions. Predicting every customer would stay already reaches 73.46% accuracy and misses every churner. Precision answers “How many flagged customers churned?” Recall answers “How many churners did we find?” F1 takes their harmonic mean. ROC-AUC measures how well scores rank churners ahead of customers who stayed.

**Why weighted XGBoost was saved.** It achieved the highest test F1 and the highest three-fold tuning F1 (0.6382). Its confusion matrix counts 295 churners found, 79 missed, 264 false alerts, and 771 correctly unflagged accounts. XGBoost with SMOTE produced a more precise outreach list but found fewer churners. Because the script uses test results to select among candidates, an independent final cohort would give a cleaner estimate of future performance.

<details>
<summary>View ROC curves and the selected model's confusion matrix</summary>

![ROC curves comparing score discrimination across all four candidates](reports/figures/roc_curve_comparison.png)

![Correct and incorrect classifications for weighted XGBoost](reports/figures/confusion_matrix_best_model.png)

</details>

## Explainability

**Global.** Which inputs most often move a score? Across the test accounts, the largest mean absolute SHAP contributions were contract commitment (0.7844), tenure (0.4668), monthly charges (0.2431), the fiber-optic flag (0.2127), and the encoded absence of online security (0.2092). Absolute values measure the size of a contribution across accounts, regardless of direction. [Full feature ranking](reports/shap_global_feature_importance.csv)

![Top features by mean absolute SHAP contribution](reports/figures/shap_global_importance.png)

**Individual.** Why did one customer receive a high score? The highest-scoring test account had one month of tenure, a month-to-month fiber-optic plan, and a monthly charge of $95.10. Its estimated churn probability was **97.30%**. Short tenure and contract commitment made the two largest upward contributions. Signed SHAP values explain movement from the model's baseline on its raw log-odds scale. A value of +0.88 does not mean an 88-percentage-point increase. These associations can guide an outreach conversation, while the customer's reason for leaving still needs investigation. [Individual feature contributions](reports/individual_prediction_explanation.csv)

![Signed SHAP contributions for the highest-scoring test account](reports/figures/shap_individual_explanation.png)

## Business impact

Increasing the cutoff reduces workload and changes which customers are reached. Both rows below refer to the same 1,409 test accounts and 374 actual churners.

| Decision cutoff | Customers flagged | Churners found | Precision | Recall |
|---|---:|---:|---:|---:|
| 50% · model evaluation | 559 | 295 | 52.77% | 78.88% |
| 60% · high-risk outreach | 456 | 257 | 56.36% | 68.72% |

At 60%, a team would review **103 fewer accounts** and reach **38 fewer actual churners**. Of the 456 flagged accounts, 449 had month-to-month contracts. A team could prioritize high monthly charges, ask new subscribers about service problems, and test whether support or contract incentives improve retention. Segment counts overlap because one customer can belong to several groups. [Segment breakdown](reports/high_risk_customer_segments.csv)

Across all test accounts, summing each score multiplied by its monthly charge gives **$40,471.57 in estimated monthly revenue exposure**. Multiplying by 12 gives $485,658.82 annualized. A separate scenario uses the $19,265.85 in monthly charges from actual churners among the flagged accounts. Preserving 10% of that revenue for 12 months would yield **$23,119.02** before costs. This is a hypothetical scenario. Measuring incremental savings requires campaign costs and a comparison group. [Business impact report](reports/phase5_business_impact_summary.md)

## Run locally

Run commands from the repository root. The raw CSV and trained pipeline are included.

~~~bash
git clone https://github.com/Ojasx18/Customer_Churn_Prediction.git
cd Customer_Churn_Prediction
python -m venv .venv
~~~

Activate the environment on macOS or Linux:

~~~bash
source .venv/bin/activate
~~~

On Windows PowerShell:

~~~powershell
.\.venv\Scripts\Activate.ps1
~~~

Install dependencies:

~~~bash
python -m pip install -r requirements.txt
~~~

**Launch the included app.** The SHAP helper imports a sibling module by name, so include the project's `src` directory on the Python import path. On macOS or Linux:

~~~bash
PYTHONPATH="$PWD/src" python -m streamlit run app.py
~~~

On Windows PowerShell:

~~~powershell
$env:PYTHONPATH = (Resolve-Path .\src).Path
python -m streamlit run app.py
~~~

**Rebuild the analysis and model.** If the raw CSV is missing, restore it with `python scripts/download_dataset.py`. The following commands regenerate the EDA figures, processed data, model comparison, saved pipeline, explanations, and retention reports in order:

~~~bash
python src/phase1_eda.py
python src/phase2_feature_engineering.py
python src/phase3_modeling.py
python src/phase4_explainability.py
python src/phase5_business_framing.py
~~~

Dependency versions in `requirements.txt` are lower bounds. If the saved model is incompatible with the installed libraries, running Phase 3 recreates it with the local environment. The SHAP and application code expect the selected estimator to be tree-based.

## Application guide

1. Open the local URL printed by Streamlit. Enter demographics, months of tenure, plan and contract details, payment method, and monthly charges. The form approximates total charges as monthly charges multiplied by tenure. Historical rate changes can make that differ from a billing ledger.
2. Select **Predict churn risk**. Read the estimated churn probability, monthly revenue, and risk band. Scores below 30% are low risk, 30% to below 60% are medium risk, and 60% or higher is high risk.
3. Read the recommendation and horizontal contribution chart. The chart shows the eight largest effects by magnitude, and the text describes the direction of the top five. For a high-risk month-to-month account, the app suggests outreach and consideration of a contract incentive.

## Repository guide

| Technology | Where it is used |
|---|---|
| Python, pandas | Data preparation, cohort summaries, feature engineering, and report generation |
| scikit-learn | Column transformations, logistic regression, stratified splits, grid search, and metrics |
| imbalanced-learn, XGBoost | Training-fold SMOTE and gradient-boosted classification |
| SHAP | Tree-based global and individual explanations |
| Matplotlib, seaborn | Static EDA and evaluation figures |
| Streamlit, Plotly | Interactive profile form, metrics, and explanation chart |
| joblib, tabulate | Persist the trained pipeline and render report tables |

~~~text
Customer_Churn_Prediction/
├── app.py                          Streamlit scoring application
├── data/raw/
│   ├── README.md                   Dataset notes
│   └── Telco-Customer-Churn.csv     Included training data
├── models/
│   ├── best_model.joblib           Fitted preprocessing and classifier
│   └── model_metadata.json          Feature lists and model selection metadata
├── notebooks/
│   └── Customer_Churn_Prediction_End_to_End.ipynb
├── reports/                        Phase summaries, metrics, explanations, and segments
│   └── figures/                    EDA, ROC, confusion matrix, and SHAP plots
├── scripts/download_dataset.py     Restore the source CSV
├── src/
│   ├── __init__.py
│   ├── phase1_eda.py
│   ├── phase2_feature_engineering.py
│   ├── phase3_modeling.py
│   ├── phase4_explainability.py
│   └── phase5_business_framing.py
├── requirements.txt
├── README.md
└── LICENSE
~~~

The [notebook walkthrough](notebooks/Customer_Churn_Prediction_End_to_End.ipynb) explores the data and reads the saved phase outputs. Running Phase 2 also creates a local `data/processed/` directory.

## Limitations and next steps

- **Class imbalance and encoding.** The training pipelines preserve the natural test distribution. Standard SMOTE interpolates after one-hot encoding, which can create fractional category indicators. A categorical-aware sampler would be a useful additional benchmark.
- **Model selection.** Use training-only cross-validation to choose both the model family and its settings, then evaluate once on a reserved cohort. A later customer cohort would also test whether the ranking holds over time.
- **Probability and outreach costs.** Evaluate calibration on validation data before using weighted model scores for revenue forecasting. Select an outreach cutoff using contact capacity, cost, and expected intervention value.
- **Retention outcomes.** Test proposed interventions against a control group, measure incremental retained revenue, and monitor changes in customer mix and model performance over time.

## Author and license

**Author:** [Ojasx18](https://github.com/Ojasx18) · [MIT License](LICENSE)
