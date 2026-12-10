"""Comprehensive FastAPI backend tests."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.dependencies import get_predictor
from src.api.schemas import (
    CATEGORICAL_OPTIONS,
    CustomerRiskRequest,
    PredictionResponse,
    RiskLevel,
)


RAW_FEATURES = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]


class StubModel:
    """Minimal model object for API metadata tests."""


class StubPredictor:
    """Prediction stub proving the API delegates rather than implementing ML."""

    def __init__(self) -> None:
        self.model = StubModel()
        self.artifact: dict[str, Any] = {"project_version": "0.1.0-test"}
        self.raw_features = list(RAW_FEATURES)
        self.expected_feature_count = 28
        self.threshold = 0.4
        self.received_customers: list[dict[str, Any]] = []
        self.failure: Exception | None = None

    def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
        self.received_customers.append(dict(customer_data))

        if self.failure is not None:
            raise self.failure

        return {
            "default_probability": 0.2439,
            "risk_level": "LOW_RISK",
            "decision_threshold": 0.4,
        }


@pytest.fixture
def stub_predictor() -> StubPredictor:
    return StubPredictor()


@pytest.fixture
def client(
    monkeypatch: pytest.MonkeyPatch,
    stub_predictor: StubPredictor,
) -> Iterator[TestClient]:
    """Return an isolated app with a stub, no external service required."""

    application = main.create_app()

    monkeypatch.setattr(main, "build_predictor", lambda: stub_predictor)
    application.dependency_overrides[get_predictor] = lambda: stub_predictor

    with TestClient(application, raise_server_exceptions=False) as test_client:
        yield test_client

    application.dependency_overrides.clear()


def assert_error_envelope(response_body: dict[str, Any]) -> None:
    """Assert the stable API error envelope."""

    assert isinstance(response_body, dict)
    assert set(response_body) == {"error"}
    error = response_body["error"]
    assert isinstance(error["code"], str) and error["code"]
    assert isinstance(error["message"], str) and error["message"]


# ---------------------------------------------------------------------------
# System + metadata endpoints
# ---------------------------------------------------------------------------


def test_root_endpoint(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == main.APP_TITLE
    assert body["version"] == main.PROJECT_VERSION
    assert body["docs_url"] == "/docs"
    assert body["openapi_url"] == "/openapi.json"
    assert body["health_url"] == "/health"
    assert body["model_info_url"] == "/model/info"
    assert body["predict_url"] == "/predict"


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["api_status"] == "available"
    assert isinstance(body["model_loaded"], bool)
    assert isinstance(body["model_artifact_available"], bool)
    assert body["model_loaded"] is True
    assert body["status"] in {"healthy", "degraded"}
    assert body["project_version"] == main.PROJECT_VERSION


def test_model_metadata_endpoint(client: TestClient) -> None:
    response = client.get("/model/info")

    assert response.status_code == 200
    body = response.json()
    assert body == {
        "model_type": "StubModel",
        "project_version": "0.1.0-test",
        "raw_feature_count": 11,
        "processed_feature_count": 28,
        "decision_threshold": 0.4,
    }

    serialized = response.text.lower()
    for forbidden in ("path", "joblib", "models/", "config/", "password", "secret"):
        assert forbidden not in serialized


def test_openapi_documentation_available(client: TestClient) -> None:
    openapi_response = client.get("/openapi.json")
    docs_response = client.get("/docs")

    assert openapi_response.status_code == 200
    assert docs_response.status_code == 200

    schema = openapi_response.json()
    assert schema["info"]["title"] == main.APP_TITLE
    assert schema["info"]["version"] == main.PROJECT_VERSION
    assert schema["paths"]["/predict"]["post"]["requestBody"]
    assert schema["paths"]["/predict"]["post"]["responses"]["200"]
    assert "CustomerRiskRequest" in schema["components"]["schemas"]
    assert "PredictionResponse" in schema["components"]["schemas"]

    request_schema = schema["components"]["schemas"]["CustomerRiskRequest"]
    assert request_schema["additionalProperties"] is False
    assert set(request_schema["required"]) == set(RAW_FEATURES)


# ---------------------------------------------------------------------------
# Valid prediction
# ---------------------------------------------------------------------------


def test_valid_prediction(
    client: TestClient,
    stub_predictor: StubPredictor,
    sample_customer: dict[str, Any],
) -> None:
    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 200
    body = response.json()

    validated_response = PredictionResponse.model_validate(body)
    assert validated_response.default_probability == pytest.approx(0.2439)
    assert validated_response.risk_level is RiskLevel.LOW_RISK
    assert validated_response.decision_threshold == pytest.approx(0.4)

    assert len(stub_predictor.received_customers) == 1
    received = stub_predictor.received_customers[0]

    # API passes exactly the 11 raw documented fields; no API-side feature
    # engineering, preprocessing, or additional fields.
    assert set(received) == set(RAW_FEATURES)
    assert len(received) == 11
    assert "loan_to_income_ratio" not in received
    assert "loan_per_emp_year" not in received
    assert "risk_burden_index" not in received
    assert received["person_age"] == sample_customer["person_age"]
    assert received["person_income"] == sample_customer["person_income"]
    assert received["loan_grade"] == sample_customer["loan_grade"]


def test_prediction_response_schema() -> None:
    response = PredictionResponse(
        default_probability=0.2439,
        risk_level=RiskLevel.LOW_RISK,
        decision_threshold=0.4,
    )

    assert response.model_dump(mode="json") == {
        "default_probability": 0.2439,
        "risk_level": "LOW_RISK",
        "decision_threshold": 0.4,
    }

    with pytest.raises(ValueError):
        PredictionResponse.model_validate(
            {
                "default_probability": 1.4,
                "risk_level": "LOW_RISK",
                "decision_threshold": 0.4,
            }
        )


# ---------------------------------------------------------------------------
# Required / invalid fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("missing_field", RAW_FEATURES)
def test_missing_required_fields_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
    missing_field: str,
) -> None:
    payload = dict(sample_customer)
    payload.pop(missing_field)

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert_error_envelope(body)
    assert body["error"]["code"] == "VALIDATION_ERROR"
    details = body["error"].get("details", [])
    assert any(missing_field in issue["field"] for issue in details)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_age", -1),
        ("person_age", 0),
        ("person_age", 121),
        ("person_age", 41.5),
        ("person_age", "41"),
        ("person_age", "not-a-number"),
        ("person_age", None),
        ("person_age", True),
        ("person_income", -1000),
        ("person_income", 0),
        ("person_income", "abc"),
        ("person_income", None),
        ("person_income", 10_000_001),
        ("person_emp_length", -1),
        ("person_emp_length", "three"),
        ("person_emp_length", None),
        ("person_emp_length", 61),
        ("loan_amnt", -500),
        ("loan_amnt", 0),
        ("loan_amnt", "ten thousand"),
        ("loan_amnt", None),
        ("loan_amnt", 1_000_001),
        ("loan_int_rate", -1),
        ("loan_int_rate", 0),
        ("loan_int_rate", 101),
        ("loan_int_rate", "high"),
        ("loan_int_rate", None),
        ("loan_percent_income", -0.1),
        ("loan_percent_income", 11),
        ("loan_percent_income", "some"),
        ("loan_percent_income", None),
        ("cb_person_cred_hist_length", -1),
        ("cb_person_cred_hist_length", 101),
        ("cb_person_cred_hist_length", 1.5),
        ("cb_person_cred_hist_length", "long"),
        ("cb_person_cred_hist_length", None),
    ],
)
def test_invalid_numerical_values_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    payload = dict(sample_customer)
    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert_error_envelope(body)
    assert body["error"]["code"] == "VALIDATION_ERROR"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_home_ownership", "PALACE"),
        ("person_home_ownership", "own"),  # supported value is uppercase OWN
        ("person_home_ownership", ""),
        ("person_home_ownership", None),
        ("person_home_ownership", 1),
        ("loan_intent", "TRAVEL"),
        ("loan_intent", "PERSONAL "),
        ("loan_intent", ""),
        ("loan_intent", None),
        ("loan_grade", "G"),
        ("loan_grade", "Z"),
        ("loan_grade", "a"),
        ("loan_grade", ""),
        ("loan_grade", None),
        ("cb_person_default_on_file", "YES"),
        ("cb_person_default_on_file", "y"),
        ("cb_person_default_on_file", ""),
        ("cb_person_default_on_file", None),
    ],
)
def test_invalid_categorical_values_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
    field: str,
    value: Any,
) -> None:
    payload = dict(sample_customer)
    payload[field] = value

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert_error_envelope(response.json())


def test_categorical_options_match_supported_model_categories() -> None:
    assert CATEGORICAL_OPTIONS["person_home_ownership"] == [
        "MORTGAGE",
        "OTHER",
        "OWN",
        "RENT",
    ]
    assert CATEGORICAL_OPTIONS["loan_intent"] == [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ]
    assert CATEGORICAL_OPTIONS["loan_grade"] == ["A", "B", "C", "D", "E", "F"]
    assert CATEGORICAL_OPTIONS["cb_person_default_on_file"] == ["N", "Y"]


def test_unexpected_input_fields_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
) -> None:
    payload = dict(sample_customer)
    payload["loan_to_income_ratio"] = 0.2
    payload["admin"] = True

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert_error_envelope(body)
    fields = [issue["field"] for issue in body["error"].get("details", [])]
    assert any("loan_to_income_ratio" in field for field in fields)
    assert any("admin" in field for field in fields)


@pytest.mark.parametrize(
    "raw_body",
    [
        "{not-json",
        "",
        "[]",
        "null",
        '"hello"',
        "123",
        '{"person_age": 41,}',
        '{"person_age": NaN}',
    ],
)
def test_malformed_requests_rejected(client: TestClient, raw_body: str) -> None:
    response = client.post(
        "/predict",
        content=raw_body,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert_error_envelope(response.json())


@pytest.mark.parametrize(
    ("field", "non_finite_literal"),
    [
        ("person_income", "NaN"),
        ("person_income", "Infinity"),
        ("loan_amnt", "-Infinity"),
        ("loan_int_rate", "NaN"),
    ],
)
def test_non_finite_numeric_json_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
    field: str,
    non_finite_literal: str,
) -> None:
    payload = dict(sample_customer)
    payload.pop(field)
    raw_json = (
        "{"
        + ",".join(
            [f'"{key}": {non_finite_literal if key == field else _json_value(value)}'
             for key, value in {**payload, field: None}.items()]
        )
        + "}"
    )

    response = client.post(
        "/predict",
        content=raw_json,
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 422
    assert_error_envelope(response.json())


def _json_value(value: Any) -> str:
    """Serialize simple verified sample values for raw JSON tests."""

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return '"' + str(value).replace('"', '\\"') + '"'


def test_non_json_content_type_rejected(
    client: TestClient,
    sample_customer: dict[str, Any],
) -> None:
    response = client.post(
        "/predict",
        content="person_age=41",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )

    assert response.status_code == 422
    assert_error_envelope(response.json())


def test_invalid_requests_do_not_call_predictor(
    client: TestClient,
    stub_predictor: StubPredictor,
    sample_customer: dict[str, Any],
) -> None:
    payload = dict(sample_customer)
    payload["loan_grade"] = "NOT_SUPPORTED"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert stub_predictor.received_customers == []


# ---------------------------------------------------------------------------
# Model readiness + prediction failures + logging
# ---------------------------------------------------------------------------


def test_model_not_ready_returns_503_without_internal_details(
    monkeypatch: pytest.MonkeyPatch,
    sample_customer: dict[str, Any],
) -> None:
    application = main.create_app()

    def fail_model_loading() -> None:
        raise FileNotFoundError("/secret/internal/models/bundle.joblib missing")

    monkeypatch.setattr(main, "build_predictor", fail_model_loading)

    with TestClient(application, raise_server_exceptions=False) as test_client:
        health_response = test_client.get("/health")
        predict_response = test_client.post("/predict", json=sample_customer)
        info_response = test_client.get("/model/info")

    assert health_response.status_code == 200
    assert health_response.json()["model_loaded"] is False
    assert health_response.json()["status"] == "degraded"

    for response in (predict_response, info_response):
        assert response.status_code == 503
        assert_error_envelope(response.json())
        assert "/secret" not in response.text
        assert "FileNotFoundError" not in response.text
        assert "traceback" not in response.text.lower()


def test_prediction_failure_returns_safe_consistent_error(
    client: TestClient,
    stub_predictor: StubPredictor,
    sample_customer: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_marker = "SENSITIVE_INCOME_45500_SECRET"
    stub_predictor.failure = RuntimeError(
        f"Internal failure involving customer income {sensitive_marker}"
    )

    response = client.post("/predict", json=sample_customer)

    assert response.status_code == 500
    body = response.json()
    assert_error_envelope(body)
    assert body["error"]["code"] == "PREDICTION_FAILED"
    assert body["error"]["message"] == "Prediction failed."
    assert sensitive_marker not in response.text
    assert "RuntimeError" not in response.text
    assert sensitive_marker not in caplog.text
    assert "45500" not in caplog.text


def test_successful_prediction_does_not_log_customer_data(
    client: TestClient,
    sample_customer: dict[str, Any],
    caplog: pytest.LogCaptureFixture,
) -> None:
    unique_income = 45500.0
    payload = dict(sample_customer)
    payload["person_income"] = unique_income

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "45500" not in caplog.text
    assert "45500.0" not in caplog.text
    assert payload["person_home_ownership"] not in caplog.text.replace(
        "person_home_ownership", ""
    )


def test_startup_and_shutdown_are_clean(
    monkeypatch: pytest.MonkeyPatch,
    stub_predictor: StubPredictor,
) -> None:
    application = main.create_app()
    monkeypatch.setattr(main, "build_predictor", lambda: stub_predictor)

    assert not hasattr(application.state, "predictor") or application.state.predictor is None

    with TestClient(application, raise_server_exceptions=False):
        assert application.state.predictor is stub_predictor

    assert application.state.predictor is None


def test_request_schema_direct_validation(sample_customer: dict[str, Any]) -> None:
    request = CustomerRiskRequest.model_validate(sample_customer)
    assert len(request.model_dump(mode="json")) == 11
