"""Pydantic schemas for API requests, responses, metadata, and errors."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.validation_contract import NUMERICAL_FEATURE_RANGES

# ---------------------------------------------------------------------------
# Categorical options
# ---------------------------------------------------------------------------
# Values verified against data/01_raw/credit_risk_data.csv and the categories_
# of the fitted OneHotEncoder stored in models/credit_risk_model_bundle.joblib.
# Do not add categories that are not supported by the trained preprocessor.


class PersonHomeOwnership(StrEnum):
    """Supported home-ownership categories."""

    MORTGAGE = "MORTGAGE"
    OTHER = "OTHER"
    OWN = "OWN"
    RENT = "RENT"


class LoanIntent(StrEnum):
    """Supported loan-purpose categories."""

    DEBTCONSOLIDATION = "DEBTCONSOLIDATION"
    EDUCATION = "EDUCATION"
    HOMEIMPROVEMENT = "HOMEIMPROVEMENT"
    MEDICAL = "MEDICAL"
    PERSONAL = "PERSONAL"
    VENTURE = "VENTURE"


class LoanGrade(StrEnum):
    """Supported lender-assigned loan grades."""

    A = "A"
    B = "B"
    C = "C"
    D = "D"
    E = "E"
    F = "F"


class CreditDefaultOnFile(StrEnum):
    """Whether a historical default appears on the applicant's file."""

    NO = "N"
    YES = "Y"


CATEGORICAL_OPTIONS: dict[str, list[str]] = {
    "person_home_ownership": [member.value for member in PersonHomeOwnership],
    "loan_intent": [member.value for member in LoanIntent],
    "loan_grade": [member.value for member in LoanGrade],
    "cb_person_default_on_file": [member.value for member in CreditDefaultOnFile],
}


class RiskLevel(StrEnum):
    """Classification produced by comparing probability with the threshold."""

    LOW_RISK = "LOW_RISK"
    HIGH_RISK = "HIGH_RISK"


# ---------------------------------------------------------------------------
# Customer request
# ---------------------------------------------------------------------------

SAMPLE_CUSTOMER: dict[str, Any] = {
    "person_age": 41,
    "person_income": 45500.0,
    "person_home_ownership": "OWN",
    "person_emp_length": 3,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 10000,
    "loan_int_rate": 12.57,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 12,
}


class CustomerRiskRequest(BaseModel):
    """Raw customer information required for a credit-risk prediction.

    No engineered features or preprocessed fields are accepted. Unknown fields
    are rejected, and every documented raw field is required.
    """

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def reject_boolean_numerical_values(cls, data: Any) -> Any:
        """Reject bool and NumPy bool scalars in every numerical field."""

        if isinstance(data, dict):
            for feature in NUMERICAL_FEATURE_RANGES:
                if feature in data and isinstance(data[feature], (bool, np.bool_)):
                    raise ValueError(f"{feature}: boolean values are not valid numbers.")

        return data

    person_age: int = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["person_age"][0],
        le=NUMERICAL_FEATURE_RANGES["person_age"][1],
        description="Applicant age in years.",
        examples=[41],
    )
    person_income: float = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["person_income"][0],
        le=NUMERICAL_FEATURE_RANGES["person_income"][1],
        allow_inf_nan=False,
        description="Annual income in monetary units.",
        examples=[45500.0],
    )
    person_home_ownership: PersonHomeOwnership = Field(
        ...,
        description="Applicant home-ownership category.",
        examples=["OWN"],
    )
    person_emp_length: float = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["person_emp_length"][0],
        le=NUMERICAL_FEATURE_RANGES["person_emp_length"][1],
        allow_inf_nan=False,
        description="Years of employment; fractional years are supported.",
        examples=[3],
    )
    loan_intent: LoanIntent = Field(
        ...,
        description="Purpose of the loan.",
        examples=["PERSONAL"],
    )
    loan_grade: LoanGrade = Field(
        ...,
        description="Lender-assigned loan grade.",
        examples=["B"],
    )
    loan_amnt: float = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["loan_amnt"][0],
        le=NUMERICAL_FEATURE_RANGES["loan_amnt"][1],
        allow_inf_nan=False,
        description="Requested loan amount.",
        examples=[10000],
    )
    loan_int_rate: float = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["loan_int_rate"][0],
        le=NUMERICAL_FEATURE_RANGES["loan_int_rate"][1],
        allow_inf_nan=False,
        description="Annual loan interest rate as a percentage.",
        examples=[12.57],
    )
    loan_percent_income: float = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["loan_percent_income"][0],
        le=NUMERICAL_FEATURE_RANGES["loan_percent_income"][1],
        allow_inf_nan=False,
        description="Loan amount divided by annual income.",
        examples=[0.22],
    )
    cb_person_default_on_file: CreditDefaultOnFile = Field(
        ...,
        description="Whether a historical default is on file (Y/N).",
        examples=["N"],
    )
    cb_person_cred_hist_length: int = Field(
        ...,
        strict=True,
        ge=NUMERICAL_FEATURE_RANGES["cb_person_cred_hist_length"][0],
        le=NUMERICAL_FEATURE_RANGES["cb_person_cred_hist_length"][1],
        description="Credit-history length in years.",
        examples=[12],
    )


# ---------------------------------------------------------------------------
# Prediction response
# ---------------------------------------------------------------------------


class PredictionResponse(BaseModel):
    """Credit-risk prediction returned by the inference engine."""

    model_config = ConfigDict(extra="forbid")

    default_probability: float = Field(
        ...,
        strict=True,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Full-precision estimated probability of default in the range [0, 1].",
        examples=[0.2439150861],
    )
    risk_level: RiskLevel = Field(
        ...,
        description="LOW_RISK or HIGH_RISK based on the decision threshold.",
        examples=["LOW_RISK"],
    )
    decision_threshold: float = Field(
        ...,
        strict=True,
        gt=0,
        lt=1,
        allow_inf_nan=False,
        description="Probability threshold used for classification.",
        examples=[0.4],
    )

    @model_validator(mode="after")
    def verify_probability_risk_consistency(self) -> PredictionResponse:
        """Reject contradictory probability / risk pairs."""

        expected_risk = (
            RiskLevel.HIGH_RISK
            if self.default_probability >= self.decision_threshold
            else RiskLevel.LOW_RISK
        )

        if self.risk_level is not expected_risk:
            raise ValueError(
                "risk_level contradicts default_probability and decision_threshold; "
                f"expected {expected_risk.value}, received {self.risk_level.value}."
            )

        return self


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------


class ModelInfoResponse(BaseModel):
    """Safe, non-sensitive model metadata."""

    model_type: str = Field(..., description="Trained model class name.")
    project_version: str = Field(..., description="Packaged project version.")
    raw_feature_count: int = Field(..., ge=1, description="Required raw input fields.")
    processed_feature_count: int = Field(
        ...,
        ge=1,
        description="Features passed to the trained model after preprocessing.",
    )
    decision_threshold: float = Field(
        ...,
        gt=0,
        lt=1,
        description="Decision threshold loaded from the model bundle.",
    )


class RootResponse(BaseModel):
    """Basic API discovery information."""

    name: str
    version: str
    description: str
    docs_url: str
    openapi_url: str
    health_url: str
    model_info_url: str
    predict_url: str


class HealthResponse(BaseModel):
    """Service and model availability."""

    status: str = Field(..., description="Overall health: healthy or degraded.")
    api_status: str = Field(..., description="API process availability.")
    model_loaded: bool = Field(..., description="Whether inference can run.")
    model_artifact_available: bool = Field(
        ...,
        description="Whether the serialized model artifact is present.",
    )
    project_version: str


class ValidationIssue(BaseModel):
    """A single safe request-validation issue."""

    field: str
    message: str
    type: str


class ErrorDetail(BaseModel):
    """Stable error payload."""

    code: str
    message: str
    details: list[ValidationIssue] | list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Consistent error response envelope."""

    error: ErrorDetail
