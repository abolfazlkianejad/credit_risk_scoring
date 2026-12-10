"""Unit tests for the Streamlit FastAPI client (no live service)."""

from __future__ import annotations

from typing import Any

import pytest
import requests

from app.services.api_client import (
    APIConnectionError,
    APIHTTPError,
    APIResponseError,
    CreditRiskAPIClient,
)
from src.api.schemas import SAMPLE_CUSTOMER


VALID_PREDICTION = {
    "default_probability": 0.2439,
    "risk_level": "LOW_RISK",
    "decision_threshold": 0.4,
}


class FakeResponse:
    """Small requests.Response test double."""

    def __init__(
        self,
        *,
        status_code: int = 200,
        payload: Any = None,
        json_error: Exception | None = None,
    ) -> None:
        self.status_code = status_code
        self.payload = payload
        self.json_error = json_error

    def json(self) -> Any:
        if self.json_error is not None:
            raise self.json_error
        return self.payload


class FakeSession:
    """Requests.Session test double with injectable outcomes."""

    def __init__(
        self,
        *,
        get_response: FakeResponse | None = None,
        post_response: FakeResponse | None = None,
        get_error: Exception | None = None,
        post_error: Exception | None = None,
    ) -> None:
        self.get_response = get_response or FakeResponse(payload={})
        self.post_response = post_response or FakeResponse(payload={})
        self.get_error = get_error
        self.post_error = post_error
        self.calls: list[dict[str, Any]] = []

    def get(self, url: str, timeout: float) -> FakeResponse:
        self.calls.append({"method": "GET", "url": url, "timeout": timeout})
        if self.get_error is not None:
            raise self.get_error
        return self.get_response

    def post(
        self,
        url: str,
        json: dict[str, Any],
        timeout: float,
    ) -> FakeResponse:
        self.calls.append(
            {
                "method": "POST",
                "url": url,
                "json": json,
                "timeout": timeout,
            }
        )
        if self.post_error is not None:
            raise self.post_error
        return self.post_response

    def close(self) -> None:
        return None


def test_successful_api_response() -> None:
    session = FakeSession(
        post_response=FakeResponse(payload=VALID_PREDICTION),
    )
    client = CreditRiskAPIClient(
        base_url="http://example.test/",
        timeout=3,
        session=session,  # type: ignore[arg-type]
    )

    result = client.predict(dict(SAMPLE_CUSTOMER))

    assert result.default_probability == pytest.approx(0.2439)
    assert result.risk_level.value == "LOW_RISK"
    assert result.decision_threshold == pytest.approx(0.4)

    call = session.calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "http://example.test/predict"
    assert call["timeout"] == 3
    assert call["json"] == SAMPLE_CUSTOMER

    # The request contains raw fields only.
    assert len(call["json"]) == 11
    assert "loan_to_income_ratio" not in call["json"]


def test_connection_failure() -> None:
    session = FakeSession(
        post_error=requests.ConnectionError("backend offline"),
    )
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises(APIConnectionError, match="Cannot connect"):
        client.predict(dict(SAMPLE_CUSTOMER))


def test_timeout_failure() -> None:
    session = FakeSession(post_error=requests.Timeout("too slow"))
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises(APIConnectionError, match="timed out"):
        client.predict(dict(SAMPLE_CUSTOMER))


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {},
        [],
        "hello",
        {"default_probability": "nope", "risk_level": "LOW_RISK", "decision_threshold": 0.4},
        {"default_probability": 1.4, "risk_level": "LOW_RISK", "decision_threshold": 0.4},
        {"default_probability": 0.2, "risk_level": "MEDIUM", "decision_threshold": 0.4},
        {"default_probability": 0.2, "risk_level": "LOW_RISK", "decision_threshold": 0.4, "x": 1},
        {"default_probability": 0.2, "risk_level": "LOW_RISK", "decision_threshold": "0.4"},
    ],
)
def test_invalid_api_response(payload: Any) -> None:
    session = FakeSession(post_response=FakeResponse(payload=payload))
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises((APIResponseError, APIHTTPError, APIConnectionError)) as exc_info:
        client.predict(dict(SAMPLE_CUSTOMER))

    # Invalid response shape must specifically be an APIResponseError. `_parse_response`
    # rejects scalar/non-JSON envelopes before Pydantic; model validation rejects
    # malformed dictionaries; both map to APIResponseError.
    assert isinstance(exc_info.value, APIResponseError), type(exc_info.value)


def test_malformed_json_response() -> None:
    session = FakeSession(
        post_response=FakeResponse(json_error=ValueError("bad json")),
    )
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises(APIResponseError, match="malformed JSON"):
        client.predict(dict(SAMPLE_CUSTOMER))


def test_http_error_handling() -> None:
    session = FakeSession(
        post_response=FakeResponse(
            status_code=422,
            payload={
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Request validation failed.",
                    "details": [],
                }
            },
        )
    )
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises(APIHTTPError, match="HTTP 422") as exc_info:
        client.predict(dict(SAMPLE_CUSTOMER))

    assert exc_info.value.status_code == 422
    assert "Request validation failed" in str(exc_info.value)


def test_http_error_with_non_json_body_still_reports_status() -> None:
    session = FakeSession(
        post_response=FakeResponse(
            status_code=503,
            json_error=ValueError("not json"),
        )
    )
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    with pytest.raises(APIHTTPError, match="HTTP 503") as exc_info:
        client.predict(dict(SAMPLE_CUSTOMER))

    assert exc_info.value.status_code == 503


def test_api_base_url_read_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9999")
    client = CreditRiskAPIClient(session=FakeSession())  # type: ignore[arg-type]

    assert client.base_url == "http://127.0.0.1:9999"


def test_check_health_and_model_info_validate_response() -> None:
    health_payload = {
        "status": "healthy",
        "api_status": "available",
        "model_loaded": True,
        "model_artifact_available": True,
        "project_version": "0.1.0",
    }
    session = FakeSession(get_response=FakeResponse(payload=health_payload))
    client = CreditRiskAPIClient(session=session)  # type: ignore[arg-type]

    health = client.check_health()
    assert health.model_loaded is True
    assert session.calls[0]["url"].endswith("/health")

    invalid_session = FakeSession(get_response=FakeResponse(payload={"ok": True}))
    invalid_client = CreditRiskAPIClient(session=invalid_session)  # type: ignore[arg-type]

    with pytest.raises(APIResponseError):
        invalid_client.check_health()
