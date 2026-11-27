from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from src.phase2_feature_engineering import clean_and_engineer_features, create_feature_matrices
from src.phase4_explainability import humanize_feature


MODEL_PATH = Path("models/best_model.joblib")
RISK_THRESHOLD = 0.60


@st.cache_resource
def load_model() -> object:
    if not MODEL_PATH.exists():
        st.error("Model file not found. Run `python src/phase3_modeling.py` first.")
        st.stop()
    return joblib.load(MODEL_PATH)


def build_customer_row(form_values: dict[str, object]) -> pd.DataFrame:
    monthly_charges = float(form_values["MonthlyCharges"])
    tenure = int(form_values["tenure"])
    total_charges = 0.0 if tenure == 0 else monthly_charges * tenure

    return pd.DataFrame(
        [
            {
                "customerID": "APP-CUSTOMER",
                "gender": form_values["gender"],
                "SeniorCitizen": int(form_values["SeniorCitizen"]),
                "Partner": form_values["Partner"],
                "Dependents": form_values["Dependents"],
                "tenure": tenure,
                "PhoneService": form_values["PhoneService"],
                "MultipleLines": form_values["MultipleLines"],
                "InternetService": form_values["InternetService"],
                "OnlineSecurity": form_values["OnlineSecurity"],
                "OnlineBackup": form_values["OnlineBackup"],
                "DeviceProtection": form_values["DeviceProtection"],
                "TechSupport": form_values["TechSupport"],
                "StreamingTV": form_values["StreamingTV"],
                "StreamingMovies": form_values["StreamingMovies"],
                "Contract": form_values["Contract"],
                "PaperlessBilling": form_values["PaperlessBilling"],
                "PaymentMethod": form_values["PaymentMethod"],
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
                "Churn": "No",
            }
        ]
    )


def prepare_features(raw_customer: pd.DataFrame) -> pd.DataFrame:
    engineered = clean_and_engineer_features(raw_customer)
    X, _y, _numeric_features, _categorical_features = create_feature_matrices(engineered)
    return X


def explain_prediction(model: object, X: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    estimator = model.named_steps["model"]
    encoded = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()
    encoded_df = pd.DataFrame(encoded, columns=feature_names)

    explainer = shap.TreeExplainer(estimator)
    shap_values = explainer.shap_values(encoded_df)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    explanation = pd.DataFrame(
        {
            "feature": feature_names,
            "shap_value": shap_values[0],
        }
    )
    explanation["business_label"] = explanation["feature"].map(humanize_feature)
    explanation["direction"] = explanation["shap_value"].apply(
        lambda value: "raises risk" if value > 0 else "lowers risk"
    )
    explanation["abs_value"] = explanation["shap_value"].abs()
    return explanation.sort_values("abs_value", ascending=False).head(8)


def risk_band(probability: float) -> str:
    if probability >= RISK_THRESHOLD:
        return "High risk"
    if probability >= 0.30:
        return "Medium risk"
    return "Low risk"


def recommendation(probability: float, form_values: dict[str, object]) -> str:
    if probability >= RISK_THRESHOLD:
        if form_values["Contract"] == "Month-to-month":
            return "Prioritize retention outreach and consider a contract upgrade incentive."
        return "Prioritize outreach with service-quality review and targeted retention support."
    if probability >= 0.30:
        return "Monitor customer health and consider proactive support if service issues appear."
    return "No immediate retention action needed; continue standard engagement."


st.set_page_config(page_title="Customer Churn Predictor", layout="wide")

st.title("Customer Churn Predictor")
st.caption("Telco churn scoring with model explanation and retention recommendation")

model = load_model()

with st.form("customer_form"):
    left, middle, right = st.columns(3)

    with left:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with middle:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])

    with right:
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )

    monthly_charges = st.slider("Monthly Charges", 18.0, 120.0, 75.0, 0.5)
    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    form_values = {
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
    }

    raw_customer = build_customer_row(form_values)
    X_customer = prepare_features(raw_customer)
    probability = float(model.predict_proba(X_customer)[0, 1])
    band = risk_band(probability)
    action = recommendation(probability, form_values)

    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric("Churn probability", f"{probability:.1%}")
    metric_middle.metric("Risk band", band)
    metric_right.metric("Monthly revenue", f"${monthly_charges:.2f}")

    st.subheader("Recommendation")
    st.write(action)

    explanation = explain_prediction(model, X_customer)
    explanation_display = explanation.copy()
    explanation_display["effect"] = explanation_display["shap_value"].round(4)

    fig = px.bar(
        explanation_display.sort_values("effect"),
        x="effect",
        y="business_label",
        color="direction",
        orientation="h",
        color_discrete_map={"raises risk": "#E45756", "lowers risk": "#4C78A8"},
        labels={"effect": "SHAP contribution", "business_label": ""},
        title="Top explanation factors",
    )
    fig.update_layout(showlegend=True, height=430)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Plain-language reasoning")
    for _, row in explanation.head(5).iterrows():
        st.write(f"- **{row['business_label']}** {row['direction']}.")
else:
    st.info("Enter customer attributes and run a prediction.")

