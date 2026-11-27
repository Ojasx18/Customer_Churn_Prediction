from __future__ import annotations

from pathlib import Path

import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight


RAW_DATA_PATH = Path("data/raw/Telco-Customer-Churn.csv")
PROCESSED_DIR = Path("data/processed")
REPORT_PATH = Path("reports/phase2_feature_engineering_summary.md")
RANDOM_STATE = 42
TEST_SIZE = 0.2


SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]


ORDINAL_CONTRACT_MAP = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2,
}


TENURE_BUCKET_LABELS = ["0-12", "13-24", "25-48", "49-60", "61-72"]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Run `python scripts/download_dataset.py` first."
        )
    return pd.read_csv(path)


def yes_service_count(value: object) -> int:
    return 1 if str(value).strip().lower() == "yes" else 0


def clean_and_engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()

    engineered["TotalCharges"] = pd.to_numeric(engineered["TotalCharges"], errors="coerce")
    engineered["ChurnBinary"] = engineered["Churn"].map({"No": 0, "Yes": 1})
    engineered["SeniorCitizen"] = engineered["SeniorCitizen"].astype(int)

    # Customers with zero tenure have blank TotalCharges in the raw dataset.
    engineered["TotalCharges"] = engineered["TotalCharges"].fillna(0)

    engineered["TenureBucket"] = pd.cut(
        engineered["tenure"],
        bins=[-1, 12, 24, 48, 60, 72],
        labels=TENURE_BUCKET_LABELS,
    ).astype(str)

    engineered["ContractOrdinal"] = engineered["Contract"].map(ORDINAL_CONTRACT_MAP)

    engineered["TotalServices"] = engineered[SERVICE_COLUMNS].apply(
        lambda row: sum(yes_service_count(value) for value in row),
        axis=1,
    )

    engineered["ChargePerService"] = (
        engineered["MonthlyCharges"] / engineered["TotalServices"].clip(lower=1)
    ).round(2)

    engineered["IsMonthToMonth"] = (engineered["Contract"] == "Month-to-month").astype(int)
    engineered["IsFiberOptic"] = (engineered["InternetService"] == "Fiber optic").astype(int)
    engineered["HasTechSupport"] = (engineered["TechSupport"] == "Yes").astype(int)
    engineered["HasOnlineSecurity"] = (engineered["OnlineSecurity"] == "Yes").astype(int)

    return engineered


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_features = [
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "ContractOrdinal",
        "TotalServices",
        "ChargePerService",
        "IsMonthToMonth",
        "IsFiberOptic",
        "HasTechSupport",
        "HasOnlineSecurity",
    ]

    categorical_features = [
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
        "TenureBucket",
    ]

    numeric_features = [column for column in numeric_features if column in df.columns]
    categorical_features = [column for column in categorical_features if column in df.columns]
    return numeric_features, categorical_features


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def create_feature_matrices(engineered: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    numeric_features, categorical_features = get_feature_columns(engineered)
    feature_columns = numeric_features + categorical_features
    X = engineered[feature_columns]
    y = engineered["ChurnBinary"]
    return X, y, numeric_features, categorical_features


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def write_dataframe_outputs(
    X_train_encoded: pd.DataFrame,
    X_test_encoded: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_smote: pd.DataFrame,
    y_train_smote: pd.Series,
    engineered: pd.DataFrame,
) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    engineered.to_csv(PROCESSED_DIR / "telco_churn_clean_engineered.csv", index=False)
    X_train_encoded.to_csv(PROCESSED_DIR / "X_train_encoded.csv", index=False)
    X_test_encoded.to_csv(PROCESSED_DIR / "X_test_encoded.csv", index=False)
    y_train.rename("ChurnBinary").to_csv(PROCESSED_DIR / "y_train.csv", index=False)
    y_test.rename("ChurnBinary").to_csv(PROCESSED_DIR / "y_test.csv", index=False)
    X_train_smote.to_csv(PROCESSED_DIR / "X_train_smote.csv", index=False)
    y_train_smote.rename("ChurnBinary").to_csv(PROCESSED_DIR / "y_train_smote.csv", index=False)


def class_distribution(y: pd.Series) -> pd.DataFrame:
    counts = y.value_counts().sort_index()
    result = counts.rename("count").reset_index().rename(columns={"index": "class"})
    result["label"] = result["ChurnBinary"].map({0: "No churn", 1: "Churn"})
    result["share"] = (result["count"] / result["count"].sum()).round(4)
    return result[["ChurnBinary", "label", "count", "share"]]


def write_summary(
    engineered: pd.DataFrame,
    X: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    X_train_encoded: pd.DataFrame,
    X_train_smote: pd.DataFrame,
    y_train_smote: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    class_weight_dict: dict[int, float],
) -> None:
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    engineered_columns = [
        "TenureBucket",
        "ContractOrdinal",
        "TotalServices",
        "ChargePerService",
        "IsMonthToMonth",
        "IsFiberOptic",
        "HasTechSupport",
        "HasOnlineSecurity",
    ]

    content = f"""# Phase 2 Feature Engineering Summary

## Objective

Phase 2 turns the cleaned Telco churn dataset into model-ready feature matrices while preserving a clear explanation of each feature decision.

## Train/Test Split

- Split strategy: stratified train/test split
- Test size: {TEST_SIZE:.0%}
- Random state: {RANDOM_STATE}
- Training rows: {len(X_train):,}
- Test rows: {len(X_test):,}

## Target Distribution

Original target distribution:

{engineered["ChurnBinary"].value_counts(normalize=True).rename("share").sort_index().round(4).to_markdown()}

Training target distribution:

{class_distribution(y_train).to_markdown(index=False)}

Test target distribution:

{class_distribution(y_test).to_markdown(index=False)}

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

{pd.Series(engineered_columns).to_markdown(index=False)}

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

{pd.Series(numeric_features).to_markdown(index=False)}

Categorical features used:

{pd.Series(categorical_features).to_markdown(index=False)}

## Encoded Feature Matrix

- Raw feature columns before encoding: {X.shape[1]}
- Encoded training columns after preprocessing: {X_train_encoded.shape[1]}
- Encoded training rows: {X_train_encoded.shape[0]:,}
- Encoded test rows: {X_test.shape[0]:,}

## Class Imbalance Handling

Two imbalance strategies are prepared for Phase 3 modeling.

### Strategy A - Class Weights

Class weights calculated from the training data:

{pd.Series(class_weight_dict, name="class_weight").rename(index={0: "No churn", 1: "Churn"}).round(4).to_markdown()}

This keeps the original dataset size but tells compatible models to penalize minority-class mistakes more heavily.

### Strategy B - SMOTE

SMOTE creates synthetic minority-class training examples after encoding.

SMOTE output distribution:

{class_distribution(y_train_smote).to_markdown(index=False)}

- Encoded training rows before SMOTE: {X_train_encoded.shape[0]:,}
- Encoded training rows after SMOTE: {X_train_smote.shape[0]:,}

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
"""

    REPORT_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    raw = load_raw_data()
    engineered = clean_and_engineer_features(raw)
    X, y, numeric_features, categorical_features = create_feature_matrices(engineered)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)
    X_train_array = preprocessor.fit_transform(X_train)
    X_test_array = preprocessor.transform(X_test)
    feature_names = get_transformed_feature_names(preprocessor)

    X_train_encoded = pd.DataFrame(X_train_array, columns=feature_names, index=X_train.index)
    X_test_encoded = pd.DataFrame(X_test_array, columns=feature_names, index=X_test.index)

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=pd.Series([0, 1]).to_numpy(),
        y=y_train.to_numpy(),
    )
    class_weight_dict = {0: float(class_weights[0]), 1: float(class_weights[1])}

    smote = SMOTE(random_state=RANDOM_STATE)
    X_train_smote_array, y_train_smote_array = smote.fit_resample(X_train_encoded, y_train)
    X_train_smote = pd.DataFrame(X_train_smote_array, columns=feature_names)
    y_train_smote = pd.Series(y_train_smote_array, name="ChurnBinary")

    write_dataframe_outputs(
        X_train_encoded=X_train_encoded,
        X_test_encoded=X_test_encoded,
        y_train=y_train,
        y_test=y_test,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
        engineered=engineered,
    )
    write_summary(
        engineered=engineered,
        X=X,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        X_train_encoded=X_train_encoded,
        X_train_smote=X_train_smote,
        y_train_smote=y_train_smote,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        class_weight_dict=class_weight_dict,
    )

    print(f"Phase 2 processed files written to {PROCESSED_DIR}")
    print(f"Phase 2 report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()

