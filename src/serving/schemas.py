"""Pydantic v2 request and response schemas for the churn prediction API."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from src.utils.logging import get_logger

_validator_logger = get_logger(__name__)


class Gender(str, Enum):
    MALE = "Male"
    FEMALE = "Female"


class YesNo(str, Enum):
    YES = "Yes"
    NO = "No"


class YesNoNoPhone(str, Enum):
    YES = "Yes"
    NO = "No"
    NO_PHONE = "No phone service"


class YesNoNoInternet(str, Enum):
    YES = "Yes"
    NO = "No"
    NO_INTERNET = "No internet service"


class InternetServiceType(str, Enum):
    DSL = "DSL"
    FIBER = "Fiber optic"
    NO = "No"


class ContractType(str, Enum):
    MONTH_TO_MONTH = "Month-to-month"
    ONE_YEAR = "One year"
    TWO_YEAR = "Two year"


class PaymentMethodType(str, Enum):
    ELECTRONIC_CHECK = "Electronic check"
    MAILED_CHECK = "Mailed check"
    BANK_TRANSFER = "Bank transfer (automatic)"
    CREDIT_CARD = "Credit card (automatic)"


class RiskTier(str, Enum):
    HIGH = "HIGH_RISK"
    MEDIUM = "MEDIUM_RISK"
    LOW = "LOW_RISK"


class CustomerFeatures(BaseModel):
    """Input schema for a single customer's raw Telco features."""

    gender: Gender = Field(..., description="Customer gender.", examples=["Male"])
    SeniorCitizen: int = Field(
        ...,
        ge=0,
        le=1,
        description="1 if customer is 65 or older, else 0.",
        examples=[0],
    )
    Partner: YesNo = Field(..., description="Has partner.", examples=["Yes"])
    Dependents: YesNo = Field(..., description="Has dependents.", examples=["No"])
    tenure: int = Field(
        ..., ge=0, le=100, description="Months with provider.", examples=[12]
    )
    PhoneService: YesNo = Field(..., description="Has phone service.", examples=["Yes"])
    MultipleLines: YesNoNoPhone = Field(
        ..., description="Has multiple lines.", examples=["No"]
    )
    InternetService: InternetServiceType = Field(
        ..., description="Internet service type.", examples=["Fiber optic"]
    )
    OnlineSecurity: YesNoNoInternet = Field(
        ..., description="Online security add-on.", examples=["No"]
    )
    OnlineBackup: YesNoNoInternet = Field(
        ..., description="Online backup add-on.", examples=["Yes"]
    )
    DeviceProtection: YesNoNoInternet = Field(
        ..., description="Device protection add-on.", examples=["No"]
    )
    TechSupport: YesNoNoInternet = Field(
        ..., description="Tech support add-on.", examples=["No"]
    )
    StreamingTV: YesNoNoInternet = Field(
        ..., description="Streaming TV add-on.", examples=["No"]
    )
    StreamingMovies: YesNoNoInternet = Field(
        ..., description="Streaming movies add-on.", examples=["No"]
    )
    Contract: ContractType = Field(
        ..., description="Contract term.", examples=["Month-to-month"]
    )
    PaperlessBilling: YesNo = Field(
        ..., description="Paperless billing.", examples=["Yes"]
    )
    PaymentMethod: PaymentMethodType = Field(
        ..., description="Payment method.", examples=["Electronic check"]
    )
    MonthlyCharges: float = Field(
        ..., gt=0, description="Monthly charge ($).", examples=[70.35]
    )
    TotalCharges: float = Field(
        ..., ge=0, description="Total charges ($).", examples=[844.20]
    )

    @model_validator(mode="after")
    def validate_charges_consistency(self) -> "CustomerFeatures":
        if self.tenure > 0:
            max_plausible = self.MonthlyCharges * (self.tenure + 1) * 1.5
            if self.TotalCharges > max_plausible:
                _validator_logger.warning(
                    "TotalCharges (%.2f) exceeds plausible maximum (%.2f) "
                    "for tenure=%d, MonthlyCharges=%.2f.",
                    self.TotalCharges,
                    max_plausible,
                    self.tenure,
                    self.MonthlyCharges,
                )
        return self


class BatchPredictionRequest(BaseModel):
    """Batch prediction request containing 1-100 customer records."""

    customers: list[CustomerFeatures] = Field(
        ..., min_length=1, max_length=100, description="List of customer records."
    )


class PredictionResponse(BaseModel):
    """Single customer churn prediction response."""

    churn_probability: float = Field(..., ge=0.0, le=1.0, examples=[0.73])
    risk_tier: RiskTier = Field(..., examples=["HIGH_RISK"])
    will_churn: bool = Field(..., examples=[True])
    threshold_used: float = Field(..., examples=[0.20])
    explainability: dict[str, float] | None = Field(
        default=None,
        description="Top 3 SHAP feature contributions for this prediction.",
    )
    request_id: str | None = Field(default=None)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response with per-customer predictions and counts."""

    predictions: list[PredictionResponse]
    total_customers: int
    high_risk_count: int
    medium_risk_count: int
    low_risk_count: int
    avg_churn_probability: float
    request_id: str | None = None


class HealthResponse(BaseModel):
    """Liveness / readiness status response."""

    status: str
    model_loaded: bool
    version: str


class ModelInfoResponse(BaseModel):
    """Active model metadata response."""

    model_name: str
    model_version: str | None = None
    optimal_threshold: float
    algorithm: str
    feature_count: int
    mlflow_run_id: str | None = None


class ErrorDetail(BaseModel):
    """Structured API error response."""

    error: str
    message: str
    request_id: str | None = None
