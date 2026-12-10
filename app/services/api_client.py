"""HTTP API client for the Credit Risk Scoring FastAPI backend.

The dashboard never loads model artifacts or performs inference itself; all
predictions are obtained by POSTing raw customer data to FastAPI.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from types import TracebackType
from typing import Any

import requests
from pydantic import ValidationError

from src.api.schemas import HealthResponse, ModelInfoResponse, PredictionResponse


DEFAULT_API_BASE_URL = "http://127.0.0.1:8000"
DEFAULT_TIMEOUT_SECONDS = 10.0

REQUEST_TIMEOUT_SECONDS_ENV = "REQUEST_TIMEOUT_SECONDS"
API_BASE_URL_ENV = "API_BASE_URL"


class APIClientError(Exception):
    """Base class for all API-client failures."""


class APIConnectionError(APIClientError):
    """The backend could not be reached."""


class APIHTTPError(APIClientError):
    """The backend returned a non-success HTTP status."""

    def __init__(self, message: str, *, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class APIResponseError(APIClientError):
    """The backend returned invalid JSON or an invalid response structure."""


def _timeout_from_environment() -> float:
    """Read a positive request timeout from the environment."""

    raw_value = os.getenv(REQUEST_TIMEOUT_SECONDS_ENV)

    if raw_value is None or raw_value == "":
        return DEFAULT_TIMEOUT_SECONDS

    try:
        timeout = float(raw_value)
    except ValueError as exc:
        raise APIClientError(
            f"{REQUEST_TIMEOUT_SECONDS_ENV} must be a positive number."
        ) from exc

    if timeout <= 0:
        raise APIClientError(
            f"{REQUEST_TIMEOUT_SECONDS_ENV} must be a positive number."
        )

    return timeout


def _server_error_message(response: requests.Response) -> str:
    """Extract only a safe server-provided message, if one is available."""

    try:
        payload = response.json()
    except ValueError:
        return ""

    if not isinstance(payload, dict):
        return ""

    error = payload.get("error")

    if isinstance(error, dict):
        message = error.get("message")
        return str(message) if message else ""

    detail = payload.get("detail")
    return detail if isinstance(detail, str) else ""


class CreditRiskAPIClient:
    """Small, reusable client for the Credit Risk Scoring API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout: float | None = None,
        session: requests.Session | None = None,
    ) -> None:
        """Configure base URL, timeout, and optional injected HTTP session.

        ``API_BASE_URL`` overrides the local default when ``base_url`` is not
        supplied. No secrets are embedded in source code.
        """

        configured_url = (
            base_url
            or os.getenv(API_BASE_URL_ENV)
            or DEFAULT_API_BASE_URL
        )

        self.base_url = configured_url.rstrip("/")
        self.timeout = timeout if timeout is not None else _timeout_from_environment()
        self._session = session if session is not None else requests.Session()
        self._owns_session = session is None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def _get(self, path: str) -> Any:
        try:
            response = self._session.get(
                self._url(path),
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise APIConnectionError(
                "The Credit Risk API request timed out. "
                "Check that the backend is running and responsive."
            ) from exc
        except requests.ConnectionError as exc:
            raise APIConnectionError(
                "Cannot connect to the Credit Risk API. "
                "Check that the backend is running."
            ) from exc
        except requests.RequestException as exc:
            raise APIConnectionError(
                "The Credit Risk API request could not be completed."
            ) from exc

        return self._parse_response(response)

    def _post(self, path: str, payload: Mapping[str, Any]) -> Any:
        try:
            response = self._session.post(
                self._url(path),
                json=dict(payload),
                timeout=self.timeout,
            )
        except requests.Timeout as exc:
            raise APIConnectionError(
                "The Credit Risk API request timed out. "
                "Check that the backend is running and responsive."
            ) from exc
        except requests.ConnectionError as exc:
            raise APIConnectionError(
                "Cannot connect to the Credit Risk API. "
                "Check that the backend is running."
            ) from exc
        except requests.RequestException as exc:
            raise APIConnectionError(
                "The Credit Risk API request could not be completed."
            ) from exc

        return self._parse_response(response)

    def _parse_response(self, response: requests.Response) -> Any:
        """Check HTTP status and parse/validate JSON response envelopes."""

        status_code = int(response.status_code)

        if not 200 <= status_code < 300:
            server_message = _server_error_message(response)
            message = f"Credit Risk API returned HTTP {status_code}."

            if server_message:
                message = f"{message} {server_message}"

            raise APIHTTPError(message, status_code=status_code)

        try:
            payload = response.json()
        except ValueError as exc:
            raise APIResponseError(
                "Credit Risk API returned malformed JSON."
            ) from exc

        if not isinstance(payload, (dict, list)):
            raise APIResponseError(
                "Credit Risk API returned an invalid JSON response structure."
            )

        return payload

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_health(self) -> HealthResponse:
        """Return validated service/model health information."""

        payload = self._get("/health")

        try:
            return HealthResponse.model_validate(payload)
        except ValidationError as exc:
            raise APIResponseError(
                "Credit Risk API returned an invalid health response."
            ) from exc

    def get_model_info(self) -> ModelInfoResponse:
        """Return validated, safe model metadata."""

        payload = self._get("/model/info")

        try:
            return ModelInfoResponse.model_validate(payload)
        except ValidationError as exc:
            raise APIResponseError(
                "Credit Risk API returned invalid model metadata."
            ) from exc

    def predict(self, customer_data: Mapping[str, Any]) -> PredictionResponse:
        """Submit raw customer data and return a validated prediction.

        Request validation remains the responsibility of FastAPI; this client
        validates that whatever returns has exactly the promised structure.
        """

        payload = self._post("/predict", customer_data)

        try:
            return PredictionResponse.model_validate(payload)
        except ValidationError as exc:
            raise APIResponseError(
                "Credit Risk API returned an invalid prediction response."
            ) from exc

    def close(self) -> None:
        """Close an internally created HTTP session."""

        if self._owns_session:
            self._session.close()

    def __enter__(self) -> "CreditRiskAPIClient":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()
