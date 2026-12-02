"""Feature engineering and routing definitions for Telco churn prediction.

This module is the single source of truth for stateless feature transformations
shared identically across training, evaluation, monitoring, and serving.

Engineered features (8 domain-motivated, non-redundant columns):
    1. tenure_group           Categorical lifecycle bin ("0-6m" .. "49m+")
    2. service_adoption_count Total active services (0-9)
    3. charge_to_tenure_ratio MonthlyCharges / (tenure + 1)
    4. avg_charge_per_service MonthlyCharges / (service_adoption_count + 1)
    5. charges_gap            TotalCharges - (MonthlyCharges * tenure)
    6. has_protection_bundle  Binary: TechSupport == "Yes" & OnlineSecurity == "Yes"
    7. is_auto_pay            Binary: automatic bank transfer or credit card
    8. m2m_and_fiber          Binary: Month-to-month contract & Fiber optic internet
"""

import pandas as pd

from src.utils.logging import get_logger

logger = get_logger(__name__)

# Engineered feature name constants
TENURE_GROUP = "tenure_group"
SERVICE_ADOPTION_COUNT = "service_adoption_count"
CHARGE_TO_TENURE_RATIO = "charge_to_tenure_ratio"
AVG_CHARGE_PER_SERVICE = "avg_charge_per_service"
CHARGES_GAP = "charges_gap"
HAS_PROTECTION_BUNDLE = "has_protection_bundle"
IS_AUTO_PAY = "is_auto_pay"
M2M_AND_FIBER = "m2m_and_fiber"

ENGINEERED_FEATURES: list[str] = [
    TENURE_GROUP,
    SERVICE_ADOPTION_COUNT,
    CHARGE_TO_TENURE_RATIO,
    AVG_CHARGE_PER_SERVICE,
    CHARGES_GAP,
    HAS_PROTECTION_BUNDLE,
    IS_AUTO_PAY,
    M2M_AND_FIBER,
]

BASE_CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "SeniorCitizen",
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
    TENURE_GROUP,
]

BASE_NUMERICAL_FEATURES: list[str] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    SERVICE_ADOPTION_COUNT,
    CHARGE_TO_TENURE_RATIO,
    AVG_CHARGE_PER_SERVICE,
    CHARGES_GAP,
]

BASE_BINARY_FEATURES: list[str] = [
    HAS_PROTECTION_BUNDLE,
    IS_AUTO_PAY,
    M2M_AND_FIBER,
]

TENURE_GROUP_ORDER: list[str] = ["0-6m", "7-12m", "13-24m", "25-48m", "49m+"]
AUTO_PAY_METHODS: frozenset[str] = frozenset(
    {
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    }
)

_REQUIRED_COLUMNS: tuple[str, ...] = (
    "tenure",
    "Contract",
    "MonthlyCharges",
    "TotalCharges",
    "InternetService",
    "TechSupport",
    "OnlineSecurity",
    "PhoneService",
    "MultipleLines",
    "OnlineBackup",
    "DeviceProtection",
    "StreamingTV",
    "StreamingMovies",
    "Partner",
    "Dependents",
    "SeniorCitizen",
    "PaymentMethod",
    "PaperlessBilling",
)


def add_tenure_group(df: pd.DataFrame) -> pd.DataFrame:
    """Bin tenure (months) into 5 lifecycle stages."""
    df[TENURE_GROUP] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, float("inf")],
        labels=TENURE_GROUP_ORDER,
        right=True,
    ).astype(str)
    return df


def add_service_adoption_count(df: pd.DataFrame) -> pd.DataFrame:
    """Count total active services subscribed (0-9)."""
    count = pd.Series(0, index=df.index)
    count += (df["PhoneService"] == "Yes").astype(int)
    count += (df["MultipleLines"] == "Yes").astype(int)
    count += (df["InternetService"] != "No").astype(int)
    for col in (
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ):
        count += (df[col] == "Yes").astype(int)
    df[SERVICE_ADOPTION_COUNT] = count
    return df


def add_has_protection_bundle(df: pd.DataFrame) -> pd.DataFrame:
    """Binary flag: 1 if subscribed to both TechSupport and OnlineSecurity."""
    df[HAS_PROTECTION_BUNDLE] = (
        (df["TechSupport"] == "Yes") & (df["OnlineSecurity"] == "Yes")
    ).astype(int)
    return df


def add_charge_to_tenure_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """Ratio of MonthlyCharges to (tenure + 1) capturing early high-bill exposure."""
    df[CHARGE_TO_TENURE_RATIO] = df["MonthlyCharges"] / (df["tenure"] + 1)
    return df


def add_avg_charge_per_service(df: pd.DataFrame) -> pd.DataFrame:
    """MonthlyCharges divided by (service_adoption_count + 1)."""
    df[AVG_CHARGE_PER_SERVICE] = df["MonthlyCharges"] / (df[SERVICE_ADOPTION_COUNT] + 1)
    return df


def add_charges_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Billing history difference: TotalCharges - (MonthlyCharges * tenure)."""
    df[CHARGES_GAP] = df["TotalCharges"] - (df["MonthlyCharges"] * df["tenure"])
    return df


def add_is_auto_pay(df: pd.DataFrame) -> pd.DataFrame:
    """Binary flag: 1 if using automatic bank transfer or credit card."""
    df[IS_AUTO_PAY] = df["PaymentMethod"].isin(AUTO_PAY_METHODS).astype(int)
    return df


def add_m2m_and_fiber(df: pd.DataFrame) -> pd.DataFrame:
    """Binary interaction flag: Month-to-month contract AND Fiber optic internet."""
    df[M2M_AND_FIBER] = (
        (df["Contract"] == "Month-to-month") & (df["InternetService"] == "Fiber optic")
    ).astype(int)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all 8 stateless feature engineering transformations."""
    missing = [c for c in _REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(
            f"engineer_features: missing required columns {missing}. "
            "Ensure preprocess() has been called before engineer_features()."
        )

    df = df.copy()
    df = add_tenure_group(df)
    df = add_service_adoption_count(df)
    df = add_charge_to_tenure_ratio(df)
    df = add_avg_charge_per_service(df)  # depends on service_adoption_count
    df = add_charges_gap(df)
    df = add_has_protection_bundle(df)
    df = add_is_auto_pay(df)
    df = add_m2m_and_fiber(df)

    logger.debug(
        "Feature engineering complete: shape=%s, added=%d features",
        df.shape,
        len(ENGINEERED_FEATURES),
    )
    return df


def get_feature_names() -> list[str]:
    """Return the complete list of feature column names after engineering."""
    return BASE_CATEGORICAL_FEATURES + BASE_NUMERICAL_FEATURES + BASE_BINARY_FEATURES


def get_categorical_features() -> list[str]:
    """Return categorical feature names for OneHotEncoder routing."""
    return BASE_CATEGORICAL_FEATURES.copy()


def get_numerical_features() -> list[str]:
    """Return numerical feature names for StandardScaler routing."""
    return BASE_NUMERICAL_FEATURES.copy()


def get_binary_features() -> list[str]:
    """Return binary 0/1 feature names for passthrough routing."""
    return BASE_BINARY_FEATURES.copy()


def get_engineered_feature_names() -> list[str]:
    """Return only the names of the 8 newly engineered columns."""
    return ENGINEERED_FEATURES.copy()
