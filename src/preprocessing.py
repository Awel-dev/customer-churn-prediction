"""Shared data loading, cleaning, splitting, and preprocessing utilities."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
TARGET_MAPPING = {"No": 0, "Yes": 1}

# SeniorCitizen is semantically a binary indicator (0/1) but is kept in
# NUMERICAL_FEATURES here to match the baseline pipelines evaluated in Phases 5–6.
NUMERICAL_FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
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
]

DEFAULT_TEST_SIZE = 0.20
DEFAULT_RANDOM_STATE = 42


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the Telco Customer Churn DataFrame.

    Converts ``TotalCharges`` to numeric after stripping whitespace and fills
    resulting missing values (zero-tenure customers) with ``0``.
    """
    cleaned = df.copy()
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].astype(str).str.strip(),
        errors="coerce",
    ).fillna(0)
    return cleaned


def load_and_clean_data(csv_path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and apply standard cleaning."""
    raw_df = pd.read_csv(csv_path)
    return clean_telco_data(raw_df)


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Separate input features (``X``) and binary target (``y``)."""
    drop_cols = [col for col in (ID_COLUMN, TARGET_COLUMN) if col in df.columns]
    X = df.drop(columns=drop_cols)

    y_raw = df[TARGET_COLUMN]
    if set(y_raw.unique()) - set(TARGET_MAPPING.keys()):
        raise ValueError(
            f"Unexpected values in '{TARGET_COLUMN}': {sorted(y_raw.unique())}"
        )
    y = y_raw.map(TARGET_MAPPING)
    return X, y


def get_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target using a reproducible stratified split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_preprocessor() -> ColumnTransformer:
    """Build the standard ColumnTransformer for scaling and one-hot encoding."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
