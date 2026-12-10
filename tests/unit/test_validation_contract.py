"""Regression tests for shared API / inference validation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.api.dependencies import get_predictor
from src.api.main import create_app
from src.api.schemas import CATEGORICAL_OPTIONS, SAMPLE_CUSTOMER, CustomerRiskRequest
from src.inference.predict import CreditRiskPredictor
from src.validation_contract import INTEGER_NUMERICAL_FEATURES, NUMERICAL_FEATURE_RANGES

NUMERICAL_FEATURES = list(NUMERICAL_FEATURE_RANGES)
CATEGORICAL_FEATURES = list(CATEGORICAL_OPTIONS)
ALL_FEATURES = list(SAMPLE_CUSTOMER)


@pytest.fixture(scope="module")
def predictor() -> CreditRiskPredictor:
    return CreditRiskPredictor(bundle_path="models/credit_risk_model_bundle.joblib")


def customer_with(field: str, value: Any) -> dict[str, Any]:
    customer = dict(SAMPLE_CUSTOMER)
    customer[field] = value
    return customer


def accepts_api(customer: dict[str, Any]) -> bool:
    try:
        CustomerRiskRequest.model_validate(customer)
    except ValidationError:
        return False
    return True


def accepts_inference(predictor: CreditRiskPredictor, customer: dict[str, Any]) -> bool:
    try:
        predictor.validate_input(customer)
    except (TypeError, ValueError):
        return False
    return True


def boundary_value(field: str, which: str) -> int | float:
    boundary = NUMERICAL_FEATURE_RANGES[field][0 if which == "minimum" else 1]
    if field in INTEGER_NUMERICAL_FEATURES:
        return int(boundary)
    return boundary


def just_below_minimum(field: str) -> int | float:
    minimum = NUMERICAL_FEATURE_RANGES[field][0]
    if field in INTEGER_NUMERICAL_FEATURES:
        return int(minimum) - 1
    return minimum - 0.001


def just_above_maximum(field: str) -> int | float:
    maximum = NUMERICAL_FEATURE_RANGES[field][1]
    if field in INTEGER_NUMERICAL_FEATURES:
        return int(maximum) + 1
    return maximum + 0.001


# ---------------------------------------------------------------------------
# Complete 11-feature contract
# ---------------------------------------------------------------------------


def test_required_fields_and_unexpected_fields_agree(predictor: CreditRiskPredictor) -> None:
    assert set(SAMPLE_CUSTOMER) == set(predictor.raw_features)
    assert len(ALL_FEATURES) == 11
    assert CustomerRiskRequest.model_config["extra"] == "forbid"

    for field in ALL_FEATURES:
        missing = valid_customer_without(field)
        assert not accepts_api(missing)
        assert not accepts_inference(predictor, missing)

    unexpected = dict(SAMPLE_CUSTOMER, unexpected_field="x")
    assert not accepts_api(unexpected)
    assert not accepts_inference(predictor, unexpected)


def valid_customer_without(field: str) -> dict[str, Any]:
    customer = dict(SAMPLE_CUSTOMER)
    customer.pop(field)
    return customer


@pytest.mark.parametrize("field", ALL_FEATURES)
def test_none_missing_and_invalid_categorical_or_numeric_values(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    invalid = customer_with(field, None)
    assert not accepts_api(invalid)
    assert not accepts_inference(predictor, invalid)

    invalid = customer_with(field, "")
    assert not accepts_api(invalid)
    assert not accepts_inference(predictor, invalid)


# ---------------------------------------------------------------------------
# Shared numeric contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize("boundary", ["minimum", "maximum"])
def test_api_and_inference_valid_boundaries_agree(
    predictor: CreditRiskPredictor,
    field: str,
    boundary: str,
) -> None:
    customer = customer_with(field, boundary_value(field, boundary))
    assert accepts_api(customer)
    assert accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_api_and_inference_reject_value_immediately_below_minimum(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = customer_with(field, just_below_minimum(field))
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_api_and_inference_reject_value_immediately_above_maximum(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = customer_with(field, just_above_maximum(field))
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize("value", [-1, -0.001, -100, -1000])
def test_api_and_inference_reject_negative_values(
    predictor: CreditRiskPredictor,
    field: str,
    value: float,
) -> None:
    customer = customer_with(field, value)
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize(
    "field",
    [
        "person_age",
        "person_income",
        "loan_amnt",
        "loan_int_rate",
    ],
)
def test_api_and_inference_reject_zero_when_minimum_is_positive(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = customer_with(field, 0)
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        "1",
        "41",
        "10000",
        "not-a-number",
        "",
        complex(1, 2),
        [1],
        (1,),
        {"value": 1},
        [],
        {},
        float("nan"),
        float("inf"),
        float("-inf"),
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_api_and_inference_invalid_numeric_types_and_values_agree(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    customer = customer_with(field, value)
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize("value", [np.int32(1), np.int64(1), np.float32(1), np.float64(1)])
def test_numpy_scalar_types_are_checked_consistently(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    """Compatible NumPy scalar values satisfy inference and API contracts."""

    minimum, maximum = NUMERICAL_FEATURE_RANGES[field]
    chosen = minimum + 1 if minimum + 1 <= maximum else minimum
    in_range = customer_with(field, type(value)(chosen))
    if field in INTEGER_NUMERICAL_FEATURES and not isinstance(value, (np.integer,)):
        # Strict integer fields reject NumPy floats even when numerically integral.
        assert not accepts_inference(predictor, in_range)
    else:
        assert accepts_inference(predictor, in_range)

    out_of_range = customer_with(field, type(value)(maximum + 1))
    assert not accepts_api(out_of_range)
    assert not accepts_inference(predictor, out_of_range)


@pytest.mark.parametrize("field", sorted(INTEGER_NUMERICAL_FEATURES))
@pytest.mark.parametrize("value", [1.0, 1.5, 18.5, 41.0, 41.5, "1", True, np.float64(1)])
def test_integer_semantic_fields_reject_invalid_types_and_fractional_values(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    customer = customer_with(field, value)
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", sorted(INTEGER_NUMERICAL_FEATURES))
def test_integer_semantic_fields_accept_valid_python_and_numpy_integers(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    minimum = int(NUMERICAL_FEATURE_RANGES[field][0])
    maximum = int(NUMERICAL_FEATURE_RANGES[field][1])
    valid = minimum + 1 if minimum + 1 <= maximum else minimum

    assert accepts_api(customer_with(field, valid))
    for value in [valid, np.int32(valid), np.int64(valid)]:
        customer = customer_with(field, value)
        assert accepts_inference(predictor, customer)

    for numpy_float in [np.float32(valid), np.float64(valid)]:
        customer = customer_with(field, numpy_float)
        assert not accepts_api(customer)
        assert not accepts_inference(predictor, customer)


# ---------------------------------------------------------------------------
# Shared categorical contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
def test_every_supported_category_is_accepted_consistently(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    fitted_categories = predictor._get_supported_categorical_values(field)
    assert sorted(CATEGORICAL_OPTIONS[field]) == sorted(fitted_categories)
    assert sorted(CATEGORICAL_OPTIONS[field]) == sorted(
        predictor._get_supported_categorical_values(field)
    )

    for category in CATEGORICAL_OPTIONS[field]:
        customer = customer_with(field, category)
        assert accepts_api(customer)
        assert accepts_inference(predictor, customer)


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        "UNKNOWN_VALUE",
        "unknown",
        "own",
        "a",
        "PERSONAL ",
        " PERSONAL",
        "PERSONAL\x00",
        1,
        1.0,
        True,
        False,
        np.bool_(True),
        np.nan,
        np.inf,
        -np.inf,
        [],
        {},
        [""],
    ],
)
def test_unknown_and_wrong_type_categorical_values_rejected_consistently(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    customer = customer_with(field, value)
    assert not accepts_api(customer)
    assert not accepts_inference(predictor, customer)


# ---------------------------------------------------------------------------
# FastAPI integration + serialized framework errors
# ---------------------------------------------------------------------------


class ConsistentStubPredictor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(customer_data))
        return {
            "default_probability": 0.2439,
            "risk_level": "LOW_RISK",
            "decision_threshold": 0.4,
        }


@pytest.fixture
def api_client() -> tuple[TestClient, ConsistentStubPredictor]:
    application = create_app()
    stub = ConsistentStubPredictor()
    application.dependency_overrides[get_predictor] = lambda: stub
    client = TestClient(application, raise_server_exceptions=False)
    return client, stub


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_income", 0.5),
        ("person_income", 0.999999),
        ("person_income", 0),
        ("person_income", -1),
        ("person_income", None),
        ("person_income", True),
        ("person_income", "1"),
        ("loan_amnt", 0.5),
        ("loan_amnt", 0),
        ("loan_amnt", -1),
        ("loan_int_rate", 0.001),
        ("loan_int_rate", 0.009999),
        ("loan_int_rate", 0),
        ("loan_int_rate", -1),
        ("person_age", 17),
        ("person_age", 121),
        ("person_age", 1.5),
        ("person_age", True),
        ("person_age", "41"),
        ("person_age", None),
        ("cb_person_cred_hist_length", -1),
        ("cb_person_cred_hist_length", 101),
        ("cb_person_cred_hist_length", 1.5),
        ("cb_person_cred_hist_length", False),
        ("loan_grade", "G"),
        ("loan_grade", "a"),
        ("loan_grade", ""),
        ("loan_grade", None),
        ("loan_intent", "UNKNOWN"),
        ("person_home_ownership", "own"),
        ("cb_person_default_on_file", "y"),
    ],
)
def test_fastapi_integration_rejects_invalid_inputs_without_calling_predictor(
    api_client: tuple[TestClient, ConsistentStubPredictor],
    field: str,
    value: Any,
) -> None:
    client, stub = api_client
    response = client.post("/predict", json=customer_with(field, value))

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "VALIDATION_ERROR"
    assert stub.calls == []


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_fastapi_integration_accepts_valid_minimum_and_maximum(
    api_client: tuple[TestClient, ConsistentStubPredictor],
    field: str,
) -> None:
    """Schema + inference-independent API boundaries accept inclusive edges."""

    client, _ = api_client

    for boundary in ["minimum", "maximum"]:
        response = client.post(
            "/predict",
            json=customer_with(field, boundary_value(field, boundary)),
        )
        # The stub does not independently validate; this checks API serialization.
        assert response.status_code == 200, response.text


@pytest.mark.parametrize(
    ("field", "non_finite_literal"),
    [
        ("person_income", "NaN"),
        ("person_income", "Infinity"),
        ("person_income", "-Infinity"),
        ("loan_amnt", "NaN"),
        ("loan_int_rate", "Infinity"),
    ],
)
def test_fastapi_raw_non_finite_json_rejected(
    api_client: tuple[TestClient, ConsistentStubPredictor],
    field: str,
    non_finite_literal: str,
) -> None:
    client, stub = api_client
    payload = dict(SAMPLE_CUSTOMER)
    payload.pop(field)
    raw_json = "{" + ",".join(
        f'"{key}": {non_finite_literal if key == field else _json_value(original)}'
        for key, original in {**payload, field: None}.items()
    ) + "}"

    response = client.post(
        "/predict",
        content=raw_json,
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422
    assert stub.calls == []


def _json_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return '"' + str(value).replace('"', '\\"') + '"'


def test_fastapi_valid_request_still_works(api_client: tuple[TestClient, ConsistentStubPredictor]) -> None:
    client, stub = api_client
    response = client.post("/predict", json=dict(SAMPLE_CUSTOMER))

    assert response.status_code == 200
    assert response.json() == {
        "default_probability": 0.2439,
        "risk_level": "LOW_RISK",
        "decision_threshold": 0.4,
    }
    assert len(stub.calls) == 1
    assert stub.calls[0] == dict(SAMPLE_CUSTOMER)
