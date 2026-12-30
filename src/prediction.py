"""Model loading, input validation, and churn prediction helpers."""

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import (
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PROJECT_ROOT,
)

MODEL_PATH = PROJECT_ROOT / "models" / "logistic_regression_pipeline.joblib"
REQUIRED_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
DEFAULT_THRESHOLD = 0.50

INTERNET_SERVICE_ADDONS = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

SAMPLE_PROFILES: Dict[str, Dict[str, Any]] = {
    "High-Risk Example": {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "MonthlyCharges": 99.65,
        "TotalCharges": 298.95,
    },
    "Low-Risk Example": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "MonthlyCharges": 68.50,
        "TotalCharges": 4110.00,
    },
}


def load_model(model_path: str | Path = MODEL_PATH):
    """Load the saved Scikit-learn churn prediction pipeline."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at: {path}. "
            "Run notebooks/04_model_development.ipynb to generate it."
        )
    try:
        return joblib.load(path)
    except Exception as exc:
        raise RuntimeError(f"Failed to load model from {path}: {exc}") from exc


def get_valid_categories(model) -> Dict[str, List[str]]:
    """Extract allowed category values directly from the fitted OneHotEncoder."""
    preprocessor = model.named_steps["preprocessor"]
    cat_encoder = preprocessor.named_transformers_["cat"]
    return {
        feature: [str(val) for val in categories]
        for feature, categories in zip(CATEGORICAL_FEATURES, cat_encoder.categories_)
    }


def _normalize_senior_citizen(value: Any) -> int:
    """Convert SeniorCitizen input (0/1 or Yes/No) to integer 0 or 1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    if isinstance(value, str):
        stripped = value.strip().lower()
        if stripped in ("0", "no"):
            return 0
        if stripped in ("1", "yes"):
            return 1
    raise ValueError(
        f"Invalid SeniorCitizen value {value!r}; expected 0, 1, 'No', or 'Yes'."
    )


def validate_customer_input(
    customer_data: Dict[str, Any],
    valid_categories: Optional[Dict[str, List[str]]] = None,
) -> Tuple[Dict[str, Any], List[str]]:
    """Validate and normalize customer input fields.

    Returns ``(cleaned_data, warnings)``. Raises ``ValueError`` for missing
    fields, out-of-range numbers, or unsupported category values.
    """
    missing = [col for col in REQUIRED_FEATURES if col not in customer_data]
    if missing:
        raise ValueError(f"Missing required customer features: {', '.join(missing)}")

    cleaned: Dict[str, Any] = {}
    warnings: List[str] = []

    # Validate numerical features
    cleaned["SeniorCitizen"] = _normalize_senior_citizen(customer_data["SeniorCitizen"])

    try:
        tenure_val = customer_data["tenure"]
        if isinstance(tenure_val, bool):
            raise ValueError("boolean not allowed")
        tenure = int(tenure_val)
        if float(tenure_val) != tenure:
            raise ValueError("must be a whole number of months")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid tenure value {customer_data['tenure']!r}: {exc}") from exc
    if tenure < 0:
        raise ValueError("tenure cannot be negative.")
    cleaned["tenure"] = tenure

    for col in ("MonthlyCharges", "TotalCharges"):
        try:
            raw = customer_data[col]
            if isinstance(raw, bool):
                raise ValueError("boolean not allowed")
            num = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {col} value {customer_data[col]!r}: {exc}") from exc
        if num < 0 or pd.isna(num):
            raise ValueError(f"{col} must be a non-negative number.")
        cleaned[col] = num

    # Validate categorical features
    for col in CATEGORICAL_FEATURES:
        val = str(customer_data[col]).strip()
        if not val:
            raise ValueError(f"Feature '{col}' cannot be empty.")
        if valid_categories is not None and col in valid_categories:
            if val not in valid_categories[col]:
                raise ValueError(
                    f"Invalid value {val!r} for '{col}'. "
                    f"Allowed values: {valid_categories[col]}"
                )
        cleaned[col] = val

    # Soft coherence warnings (do not block prediction)
    if cleaned["tenure"] == 0 and cleaned["TotalCharges"] > 0:
        warnings.append(
            "Tenure is 0 months, but TotalCharges is greater than 0. "
            "In the training dataset, all zero-tenure customers had TotalCharges = 0."
        )
    elif cleaned["tenure"] >= 2 and cleaned["TotalCharges"] < cleaned["MonthlyCharges"]:
        warnings.append(
            "TotalCharges is lower than a single month's MonthlyCharges despite "
            f"a tenure of {cleaned['tenure']} months."
        )

    if cleaned["PhoneService"] == "No" and cleaned["MultipleLines"] != "No phone service":
        warnings.append(
            "PhoneService is 'No', so MultipleLines is normally 'No phone service'."
        )
    if cleaned["InternetService"] == "No":
        mismatched = [
            col for col in INTERNET_SERVICE_ADDONS if cleaned[col] != "No internet service"
        ]
        if mismatched:
            warnings.append(
                "InternetService is 'No', so internet add-ons are normally "
                f"'No internet service' (check: {', '.join(mismatched)})."
            )

    return cleaned, warnings


def build_input_dataframe(customer_data: Dict[str, Any]) -> pd.DataFrame:
    """Create a single-row DataFrame ordered to match the trained pipeline."""
    row = {col: customer_data[col] for col in REQUIRED_FEATURES}
    return pd.DataFrame([row])[REQUIRED_FEATURES]


def predict_churn(
    customer_data: Dict[str, Any],
    model=None,
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Any]:
    """Validate inputs and predict churn class and probabilities.

    Parameters
    ----------
    customer_data : dict
        Mapping containing all 19 raw input features.
    model : optional Pipeline
        Preloaded Scikit-learn pipeline. Loaded from ``MODEL_PATH`` if omitted.
    threshold : float, default=DEFAULT_THRESHOLD
        Decision threshold in ``(0, 1)`` applied to the churn probability.
    """
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must be between 0 and 1 (exclusive); got {threshold!r}.")

    pipeline = load_model() if model is None else model
    valid_categories = get_valid_categories(pipeline)
    cleaned, warnings = validate_customer_input(customer_data, valid_categories)
    input_df = build_input_dataframe(cleaned)

    probs = pipeline.predict_proba(input_df)[0]
    no_churn_prob = float(probs[0])
    churn_prob = float(probs[1])
    pred_class = int(churn_prob >= threshold)

    return {
        "prediction": pred_class,
        "label": "Churn" if pred_class == 1 else "No Churn",
        "churn_probability": churn_prob,
        "no_churn_probability": no_churn_prob,
        "threshold": float(threshold),
        "warnings": warnings,
    }


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def _format_driver_label(feature: str, value: Any) -> str:
    """Produce a concise, human-readable label for a customer feature value."""
    if feature == "tenure":
        months = int(value)
        prefix = "Short tenure" if months <= 12 else ("Long tenure" if months >= 36 else "Tenure")
        return f"{prefix} ({months} mo)"
    if feature == "Contract":
        return f"{value} contract"
    if feature == "InternetService":
        return "No internet service" if value == "No" else f"{value} internet"
    if feature == "PaymentMethod":
        return str(value)
    if feature == "MonthlyCharges":
        return f"Monthly charges (${float(value):.2f})"
    if feature == "TotalCharges":
        return f"Total charges (${float(value):.2f})"
    if feature == "SeniorCitizen":
        return "Senior citizen" if int(value) == 1 else "Non-senior customer"
    if feature == "PaperlessBilling":
        return "Paperless billing" if value == "Yes" else "Mailed billing"
    if feature in INTERNET_SERVICE_ADDONS:
        pretty = {
            "OnlineSecurity": "Online Security",
            "OnlineBackup": "Online Backup",
            "DeviceProtection": "Device Protection",
            "TechSupport": "Tech Support",
            "StreamingTV": "Streaming TV",
            "StreamingMovies": "Streaming Movies",
        }[feature]
        if value == "Yes":
            return f"{pretty} enabled"
        if value == "No":
            return f"No {pretty}"
        return f"{pretty}: {value}"
    if feature == "PhoneService":
        return "Phone service" if value == "Yes" else "No phone service"
    if feature == "MultipleLines":
        if value == "Yes":
            return "Multiple phone lines"
        if value == "No":
            return "Single phone line"
        return "No phone service"
    if feature in ("Partner", "Dependents"):
        return f"Has {feature.lower()}" if value == "Yes" else f"No {feature.lower()}"
    return f"{feature}: {value}"


def get_top_risk_drivers(
    customer_data: Dict[str, Any],
    model=None,
    top_n: int = 5,
) -> List[Dict[str, Any]]:
    """Return the top per-customer churn risk drivers from Logistic Regression.

    Each driver reports the exact log-odds contribution ``x_i * coef_i`` grouped
    by original feature and the corresponding single-feature probability shift
    ``p(x) - sigmoid(logit(x) - contribution)`` in percentage points.
    """
    pipeline = load_model() if model is None else model
    valid_categories = get_valid_categories(pipeline)
    cleaned, _ = validate_customer_input(customer_data, valid_categories)
    input_df = build_input_dataframe(cleaned)

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_tx = preprocessor.transform(input_df)
    if hasattr(X_tx, "toarray"):
        x_vec = X_tx.toarray()[0]
    else:
        x_vec = np.asarray(X_tx)[0]

    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]
    intercept = float(classifier.intercept_[0])

    # Group transformed feature contributions back to original raw features
    grouped: Dict[str, float] = {}
    for fname, x_val, coef in zip(feature_names, x_vec, coefs):
        contrib = float(x_val * coef)
        if contrib == 0.0:
            continue
        if fname.startswith("num__"):
            raw_feat = fname[len("num__"):]
        elif fname.startswith("cat__"):
            rest = fname[len("cat__"):]
            raw_feat = next(
                (col for col in CATEGORICAL_FEATURES if rest.startswith(f"{col}_")),
                rest,
            )
        else:
            raw_feat = fname
        grouped[raw_feat] = grouped.get(raw_feat, 0.0) + contrib

    total_logit = intercept + sum(grouped.values())
    base_prob = _sigmoid(total_logit)

    drivers = []
    for feat, log_odds_contrib in grouped.items():
        without_feat_prob = _sigmoid(total_logit - log_odds_contrib)
        delta_pct_pts = (base_prob - without_feat_prob) * 100.0
        drivers.append({
            "feature": feat,
            "label": _format_driver_label(feat, cleaned[feat]),
            "log_odds_impact": log_odds_contrib,
            "prob_impact_pp": delta_pct_pts,
        })

    drivers.sort(key=lambda d: abs(d["prob_impact_pp"]), reverse=True)
    return drivers[:top_n]
