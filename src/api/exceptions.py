"""Consistent exception types for the Credit Risk Scoring API."""

from __future__ import annotations

from typing import Any


class CreditRiskAPIError(Exception):
    """Base exception for safe, client-facing API errors.

    Attributes:
        message: Human-readable message safe to return to API clients.
        code: Stable machine-readable error code.
        status_code: HTTP status code used in the response.
        details: Optional structured details that contain no customer data
            or internal implementation information.
    """

    def __init__(
        self,
        message: str,
        *,
        code: str = "API_ERROR",
        status_code: int = 500,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code
        self.details = details


class ModelNotReadyError(CreditRiskAPIError):
    """Raised when the prediction model is not loaded."""

    def __init__(self, message: str = "Prediction model is not ready.") -> None:
        super().__init__(message, code="MODEL_NOT_READY", status_code=503)


class PredictionInputError(CreditRiskAPIError):
    """Raised when customer input cannot be processed."""

    def __init__(
        self,
        message: str = "Prediction input could not be processed.",
        *,
        details: list[dict[str, Any]] | None = None,
    ) -> None:
        super().__init__(
            message,
            code="INVALID_INPUT",
            status_code=422,
            details=details,
        )


class PredictionError(CreditRiskAPIError):
    """Raised when prediction fails for a non-input reason."""

    def __init__(self, message: str = "Prediction failed.") -> None:
        super().__init__(message, code="PREDICTION_FAILED", status_code=500)


class ModelInfoError(CreditRiskAPIError):
    """Raised when safe model metadata cannot be returned."""

    def __init__(self, message: str = "Model metadata is unavailable.") -> None:
        super().__init__(message, code="MODEL_INFO_UNAVAILABLE", status_code=503)
