from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
MPL_CONFIG_DIR = Path(".matplotlib")
MPL_CONFIG_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from phase2_feature_engineering import (
    RANDOM_STATE,
    TEST_SIZE,
    build_preprocessor,
    clean_and_engineer_features,
    create_feature_matrices,
    load_raw_data,
)


MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
FIGURES_DIR = Path("reports/figures")
MODEL_COMPARISON_PATH = REPORTS_DIR / "model_comparison.csv"
SUMMARY_PATH = REPORTS_DIR / "phase3_modeling_summary.md"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"


def make_train_test_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, list[str], list[str]]:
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
    return X_train, X_test, y_train, y_test, engineered, numeric_features, categorical_features


def build_candidate_models(
    numeric_features: list[str],
    categorical_features: list[str],
    y_train: pd.Series,
) -> dict[str, tuple[object, dict[str, list[object]]]]:
    preprocessor = build_preprocessor(numeric_features, categorical_features)
    negative_count = int((y_train == 0).sum())
    positive_count = int((y_train == 1).sum())
    scale_pos_weight = negative_count / positive_count

    logistic_class_weight = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    logistic_smote = ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "model",
                LogisticRegression(
                    max_iter=2000,
                    solver="liblinear",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    xgboost_class_weight = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    scale_pos_weight=scale_pos_weight,
                    n_jobs=2,
                ),
            ),
        ]
    )

    xgboost_smote = ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            (
                "model",
                XGBClassifier(
                    objective="binary:logistic",
                    eval_metric="logloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=2,
                ),
            ),
        ]
    )

    return {
        "Logistic Regression + Class Weights": (
            logistic_class_weight,
            {"model__C": [0.1, 1.0, 3.0]},
        ),
        "Logistic Regression + SMOTE": (
            logistic_smote,
            {"model__C": [0.1, 1.0, 3.0]},
        ),
        "XGBoost + Class Weight": (
            xgboost_class_weight,
            {
                "model__n_estimators": [120, 220],
                "model__max_depth": [3, 4],
                "model__learning_rate": [0.05, 0.1],
                "model__subsample": [0.9],
                "model__colsample_bytree": [0.9],
            },
        ),
        "XGBoost + SMOTE": (
            xgboost_smote,
            {
                "model__n_estimators": [120, 220],
                "model__max_depth": [3, 4],
                "model__learning_rate": [0.05, 0.1],
                "model__subsample": [0.9],
                "model__colsample_bytree": [0.9],
            },
        ),
    }


def evaluate_model(name: str, estimator: object, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, object]:
    probabilities = estimator.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def tune_and_compare_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[pd.DataFrame, object, str, dict[str, object]]:
    candidates = build_candidate_models(numeric_features, categorical_features, y_train)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    rows: list[dict[str, object]] = []
    fitted_models: dict[str, object] = {}
    best_params: dict[str, object] = {}

    for name, (pipeline, param_grid) in candidates.items():
        print(f"Training {name}...")
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="f1",
            cv=cv,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X_train, y_train)
        fitted_models[name] = search.best_estimator_
        best_params[name] = search.best_params_

        metrics = evaluate_model(name, search.best_estimator_, X_test, y_test)
        metrics["cv_best_f1"] = search.best_score_
        metrics["best_params"] = json.dumps(search.best_params_)
        rows.append(metrics)

    comparison = pd.DataFrame(rows).sort_values(["f1", "roc_auc"], ascending=False)
    best_model_name = str(comparison.iloc[0]["model"])
    best_model = fitted_models[best_model_name]
    return comparison, best_model, best_model_name, best_params


def save_roc_curve(models: dict[str, object], X_test: pd.DataFrame, y_test: pd.Series) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 6))
    for name, model in models.items():
        probabilities = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        auc = roc_auc_score(y_test, probabilities)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    plt.title("ROC Curve Comparison")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "roc_curve_comparison.png", dpi=160)
    plt.close()


def save_confusion_matrix(best_model: object, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    predictions = best_model.predict(X_test)
    cm = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No churn", "Churn"])
    display.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix_best_model.png", dpi=160)
    plt.close()


def write_summary(comparison: pd.DataFrame, best_model_name: str) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rounded = comparison.copy()
    for column in ["accuracy", "precision", "recall", "f1", "roc_auc", "cv_best_f1"]:
        rounded[column] = rounded[column].astype(float).round(4)

    best_row = rounded.iloc[0]
    content = f"""# Phase 3 Modeling Summary

## Objective

Phase 3 compares a transparent baseline model against a stronger gradient-boosted model while testing two imbalance strategies: class weights and SMOTE.

## Why Accuracy Alone Is Misleading

Only about one quarter of customers churn in this dataset. A model can achieve acceptable accuracy by mostly predicting "No churn", but that would fail the business goal of identifying at-risk customers. This is why the comparison emphasizes precision, recall, F1-score, and ROC-AUC.

## Model Comparison

{rounded.to_markdown(index=False)}

## Selected Best Model

The selected model is **{best_model_name}** because it produced the strongest F1-score, with ROC-AUC used as a secondary ranking signal.

Best model test metrics:

- Accuracy: {best_row["accuracy"]:.4f}
- Precision: {best_row["precision"]:.4f}
- Recall: {best_row["recall"]:.4f}
- F1-score: {best_row["f1"]:.4f}
- ROC-AUC: {best_row["roc_auc"]:.4f}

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
"""
    SUMMARY_PATH.write_text(content, encoding="utf-8")


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _engineered, numeric_features, categorical_features = make_train_test_data()
    comparison, best_model, best_model_name, _best_params = tune_and_compare_models(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
    )

    MODEL_COMPARISON_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    joblib.dump(best_model, BEST_MODEL_PATH)

    # Refit fitted models once more for the ROC chart from model comparison names.
    model_names = comparison["model"].tolist()
    fitted_for_roc = {}
    candidates = build_candidate_models(numeric_features, categorical_features, y_train)
    for name in model_names:
        pipeline, param_grid = candidates[name]
        params = json.loads(str(comparison.loc[comparison["model"] == name, "best_params"].iloc[0]))
        pipeline.set_params(**params)
        pipeline.fit(X_train, y_train)
        fitted_for_roc[name] = pipeline

    save_roc_curve(fitted_for_roc, X_test, y_test)
    save_confusion_matrix(best_model, X_test, y_test, best_model_name)
    write_summary(comparison, best_model_name)

    metadata = {
        "best_model_name": best_model_name,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "model_path": str(BEST_MODEL_PATH),
        "comparison_path": str(MODEL_COMPARISON_PATH),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Best model: {best_model_name}")
    print(f"Model comparison written to {MODEL_COMPARISON_PATH}")
    print(f"Best model saved to {BEST_MODEL_PATH}")
    print(f"Phase 3 report written to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
