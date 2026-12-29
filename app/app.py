"""Streamlit web application for Customer Churn Prediction."""

from pathlib import Path
import sys

import streamlit as st

# Ensure project root is importable regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.prediction import (
    DEFAULT_THRESHOLD,
    INTERNET_SERVICE_ADDONS,
    MODEL_PATH,
    SAMPLE_PROFILES,
    get_valid_categories,
    load_model,
    predict_churn,
)

DEFAULT_FORM_VALUES = {
    "gender": "Male",
    "SeniorCitizen": "No",
    "Partner": "No",
    "Dependents": "No",
    "tenure": 12,
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "MonthlyCharges": 75.50,
    "TotalCharges": 906.00,
    "auto_total_charges": False,
}

ADDON_LABELS = {
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
}


@st.cache_resource
def load_cached_model():
    """Load the saved Scikit-learn pipeline once per server session."""
    return load_model(MODEL_PATH)


def _apply_profile(profile: dict) -> None:
    """Copy a customer profile into Streamlit session state."""
    for key, value in DEFAULT_FORM_VALUES.items():
        if key == "auto_total_charges":
            st.session_state[key] = False
        elif key == "SeniorCitizen":
            raw = profile.get("SeniorCitizen", value)
            st.session_state[key] = "Yes" if raw in (1, "1", "Yes", True) else "No"
        else:
            st.session_state[key] = profile.get(key, value)
    st.session_state.pop("last_result", None)


def _init_session_state() -> None:
    """Initialize default widget values on first load."""
    for key, value in DEFAULT_FORM_VALUES.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _sanitize_option(key: str, options: list[str]) -> None:
    """Ensure session state value stays valid when dependent options change."""
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]


def main() -> None:
    st.set_page_config(
        page_title="Customer Churn Prediction System",
        page_icon="📊",
        layout="centered",
    )

    st.title("📊 Customer Churn Prediction System")
    st.caption(
        "Machine learning prototype using the trained **Logistic Regression** pipeline "
        "to estimate whether a customer is likely to churn or remain."
    )

    # Load trained pipeline safely
    try:
        model = load_cached_model()
        valid_categories = get_valid_categories(model)
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(f"Could not load the trained model: {exc}")
        st.info(
            "Run `notebooks/04_model_development.ipynb` to generate "
            "`models/logistic_regression_pipeline.joblib`, then reload this page."
        )
        st.stop()

    _init_session_state()

    # Sidebar: presets, model info, and configurable decision threshold
    with st.sidebar:
        st.header("Quick Demo Presets")
        st.caption("Fill all 19 customer fields instantly to test different profiles.")
        if st.button("Load High-Risk Example", width="stretch"):
            _apply_profile(SAMPLE_PROFILES["High-Risk Example"])
        if st.button("Load Low-Risk Example", width="stretch"):
            _apply_profile(SAMPLE_PROFILES["Low-Risk Example"])
        if st.button("Reset to Defaults", width="stretch"):
            _apply_profile(DEFAULT_FORM_VALUES)

        st.divider()
        st.subheader("Selected Model")
        st.markdown(
            "- **Algorithm:** Logistic Regression\n"
            "- **Test Accuracy:** `0.8055`\n"
            "- **Test Precision:** `0.6572`\n"
            "- **Test Recall:** `0.5588`\n"
            "- **Test F1-Score:** `0.6040`\n"
            "- **Test ROC-AUC:** `0.8421`"
        )

        st.divider()
        with st.expander("Advanced Settings"):
            threshold = st.slider(
                "Decision Threshold",
                min_value=0.10,
                max_value=0.90,
                value=DEFAULT_THRESHOLD,
                step=0.01,
                help=(
                    "A customer is predicted as 'Churn' when estimated churn "
                    "probability is greater than or equal to this threshold."
                ),
            )
            st.caption(
                f"Default `{DEFAULT_THRESHOLD:.2f}` matches Phase 6 evaluation. "
                "Lowering the threshold catches more churners (higher recall) "
                "with more false positives (lower precision)."
            )

    st.info(
        "Enter the customer's details across the four sections below and click "
        "**Predict Customer Churn**. Dependent service options update automatically."
    )

    # Section 1: Demographics
    st.subheader("1. Demographic Information")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        gender = st.selectbox("Gender", valid_categories["gender"], key="gender")
    with d2:
        senior_label = st.selectbox("Senior Citizen", ["No", "Yes"], key="SeniorCitizen")
    with d3:
        partner = st.selectbox("Partner", valid_categories["Partner"], key="Partner")
    with d4:
        dependents = st.selectbox(
            "Dependents", valid_categories["Dependents"], key="Dependents"
        )

    # Section 2: Account Information
    st.subheader("2. Account Information")
    a1, a2 = st.columns(2)
    with a1:
        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            max_value=120,
            step=1,
            key="tenure",
        )
        paperless = st.selectbox(
            "Paperless Billing",
            valid_categories["PaperlessBilling"],
            key="PaperlessBilling",
        )
    with a2:
        contract = st.selectbox(
            "Contract Type", valid_categories["Contract"], key="Contract"
        )
        payment_method = st.selectbox(
            "Payment Method", valid_categories["PaymentMethod"], key="PaymentMethod"
        )

    # Section 3: Services (live dependent locking)
    st.subheader("3. Service Subscriptions")
    s1, s2, s3 = st.columns(3)
    with s1:
        phone_service = st.selectbox(
            "Phone Service", valid_categories["PhoneService"], key="PhoneService"
        )
    with s2:
        if phone_service == "No":
            st.session_state["MultipleLines"] = "No phone service"
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No phone service"],
                key="MultipleLines",
                disabled=True,
            )
        else:
            ml_options = ["No", "Yes"]
            _sanitize_option("MultipleLines", ml_options)
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ml_options,
                key="MultipleLines",
            )
    with s3:
        internet_service = st.selectbox(
            "Internet Service",
            valid_categories["InternetService"],
            key="InternetService",
        )

    addon_values = {}
    addon_cols = st.columns(3)
    if internet_service == "No":
        st.caption("No internet service selected — all internet add-ons are locked.")
    for idx, feature in enumerate(INTERNET_SERVICE_ADDONS):
        with addon_cols[idx % 3]:
            if internet_service == "No":
                st.session_state[feature] = "No internet service"
                addon_values[feature] = st.selectbox(
                    ADDON_LABELS[feature],
                    ["No internet service"],
                    key=feature,
                    disabled=True,
                )
            else:
                addon_options = ["No", "Yes"]
                _sanitize_option(feature, addon_options)
                addon_values[feature] = st.selectbox(
                    ADDON_LABELS[feature],
                    addon_options,
                    key=feature,
                )

    # Section 4: Financial Information
    st.subheader("4. Financial Information")
    f1, f2 = st.columns(2)
    with f1:
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=500.0,
            step=1.0,
            format="%.2f",
            key="MonthlyCharges",
        )
    with f2:
        auto_calc = st.checkbox(
            "Auto-calculate Total Charges (tenure × Monthly Charges)",
            key="auto_total_charges",
        )
        if auto_calc:
            computed_total = round(float(tenure) * float(monthly_charges), 2)
            st.session_state["TotalCharges"] = computed_total
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=50000.0,
                step=10.0,
                format="%.2f",
                key="TotalCharges",
                disabled=True,
            )
        else:
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=50000.0,
                step=10.0,
                format="%.2f",
                key="TotalCharges",
            )

    customer_input = {
        "gender": gender,
        "SeniorCitizen": 1 if senior_label == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": int(tenure),
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment_method,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        **addon_values,
        "MonthlyCharges": float(monthly_charges),
        "TotalCharges": float(total_charges),
    }

    st.divider()
    if st.button("Predict Customer Churn", type="primary", width="stretch"):
        try:
            result = predict_churn(customer_input, model=model, threshold=threshold)
            st.session_state["last_result"] = result
        except ValueError as exc:
            st.session_state.pop("last_result", None)
            st.error(f"Invalid input: {exc}")

    # Display result only after a prediction is submitted
    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        churn_prob = result["churn_probability"]
        stay_prob = result["no_churn_probability"]
        active_threshold = result["threshold"]

        st.subheader("Prediction Result")
        if result["prediction"] == 1:
            st.error(
                f"**Prediction: Churn (Likely to Leave)** — Estimated churn probability "
                f"exceeds or equals the active threshold (`{active_threshold:.2f}`)."
            )
        else:
            st.success(
                f"**Prediction: No Churn (Likely to Stay)** — Estimated churn probability "
                f"is below the active threshold (`{active_threshold:.2f}`)."
            )

        m1, m2 = st.columns(2)
        m1.metric("Estimated Churn Probability", f"{churn_prob * 100:.1f}%")
        m2.metric("Estimated Retention Probability", f"{stay_prob * 100:.1f}%")

        st.progress(min(max(churn_prob, 0.0), 1.0))

        for msg in result["warnings"]:
            st.warning(msg)

        if abs(threshold - active_threshold) > 1e-9:
            st.caption(
                f"Note: This prediction used threshold `{active_threshold:.2f}`. "
                "Click **Predict Customer Churn** again to apply the updated threshold "
                f"`{threshold:.2f}`."
            )

    st.divider()
    st.caption(
        "**Disclaimer:** This academic prototype is trained on the fictional IBM/Kaggle "
        "Telco Customer Churn dataset. Predictions are probability estimates to support "
        "human decision-making, not guaranteed outcomes."
    )


if __name__ == "__main__":
    main()
