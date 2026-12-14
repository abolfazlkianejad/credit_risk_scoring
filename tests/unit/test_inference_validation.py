"""Focused validation tests for CreditRiskPredictor.validate_input()."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.api.schemas import SAMPLE_CUSTOMER
from src.inference.predict import CreditRiskPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"

NUMERICAL_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

INTEGER_FEATURES = {
    "person_age",
    "cb_person_cred_hist_length",
}

NUMERICAL_BOUNDS: dict[str, tuple[float, float]] = {
    "person_age": (18, 120),
    "person_income": (1, 10_000_000),
    "person_emp_length": (0, 60),
    "loan_amnt": (1, 1_000_000),
    "loan_int_rate": (0.01, 100),
    "loan_percent_income": (0, 10),
    "cb_person_cred_hist_length": (0, 100),
}

SUPPORTED_CATEGORIES: dict[str, list[str]] = {
    "person_home_ownership": ["MORTGAGE", "OTHER", "OWN", "RENT"],
    "loan_intent": [
        "DEBTCONSOLIDATION",
        "EDUCATION",
        "HOMEIMPROVEMENT",
        "MEDICAL",
        "PERSONAL",
        "VENTURE",
    ],
    "loan_grade": ["A", "B", "C", "D", "E", "F"],
    "cb_person_default_on_file": ["N", "Y"],
}


@pytest.fixture(scope="module")
def predictor() -> CreditRiskPredictor:
    """Return a real predictor backed by the unmodified packaged artifact."""

    assert MODEL_BUNDLE_PATH.is_file(), "Packaged model bundle is required."
    return CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)


def valid_customer() -> dict[str, Any]:
    """Return an independent valid raw customer."""

    return dict(SAMPLE_CUSTOMER)


def customer_with(field: str, value: Any) -> dict[str, Any]:
    """Return a valid customer with one field replaced."""

    customer = valid_customer()
    customer[field] = value
    return customer


# ---------------------------------------------------------------------------
# Input structure
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [None, [], [1], "customer", "", 123, 12.5, True, False, {1, 2}, (1, 2)],
)
def test_non_dictionary_input_rejected(
    predictor: CreditRiskPredictor,
    value: Any,
) -> None:
    with pytest.raises(TypeError, match="customer_data must be a dictionary"):
        predictor.validate_input(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("field", NUMERICAL_FEATURES + CATEGORICAL_FEATURES)
def test_missing_required_features_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = valid_customer()
    customer.pop(field)

    with pytest.raises(ValueError, match="Missing required features.*" + field):
        predictor.validate_input(customer)


@pytest.mark.parametrize(
    "field",
    NUMERICAL_FEATURES + CATEGORICAL_FEATURES,
)
def test_unexpected_features_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = valid_customer()
    customer[f"unexpected_{field}"] = "x"

    with pytest.raises(ValueError, match="Unexpected features received"):
        predictor.validate_input(customer)


def test_truly_unexpected_feature_name_is_reported(
    predictor: CreditRiskPredictor,
) -> None:
    customer = customer_with("not_a_real_field", 1)

    with pytest.raises(ValueError, match="not_a_real_field"):
        predictor.validate_input(customer)


@pytest.mark.parametrize("field", NUMERICAL_FEATURES + CATEGORICAL_FEATURES)
def test_none_values_rejected(predictor: CreditRiskPredictor, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, None))


# ---------------------------------------------------------------------------
# Numerical validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        math.inf,
        -math.inf,
        math.nan,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_values_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize("value", [True, False, np.bool_(True), np.bool_(False)])
def test_boolean_numerical_values_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises(TypeError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        "41",
        "10000",
        "1",
        "1.5",
        "not-a-number",
        "",
        "NaN",
        "Infinity",
        "-Infinity",
    ],
)
def test_numeric_and_invalid_strings_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: str,
) -> None:
    with pytest.raises(TypeError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        complex(1, 2),
        complex(1, 0),
        np.complex64(1 + 2j),
        np.complex128(1 + 2j),
    ],
)
def test_complex_numbers_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises(TypeError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        [1],
        [],
        (1,),
        (),
        {"value": 1},
        {},
        [1, 2, 3],
        np.array([1]),
        np.array(1),
        object(),
        pd.NA,
        pd.NaT,
    ],
)
def test_unsupported_numerical_objects_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        predictor.validate_input(customer_with(field, value))


def test_valid_python_integers_and_floats_accepted(
    predictor: CreditRiskPredictor,
) -> None:
    customer = valid_customer()
    customer.update(
        {
            "person_age": 41,
            "person_income": 45500,  # valid Python integer
            "person_emp_length": 3.5,  # valid Python float
            "loan_amnt": 10000.0,
            "loan_int_rate": 12.57,
            "loan_percent_income": 0.22,
            "cb_person_cred_hist_length": 12,
        }
    )

    predictor.validate_input(customer)

    float_customer = valid_customer()
    float_customer["person_income"] = 45500.5
    float_customer["loan_amnt"] = 10000.5
    predictor.validate_input(float_customer)


def test_valid_numpy_scalar_values_accepted(
    predictor: CreditRiskPredictor,
) -> None:
    customer = valid_customer()
    customer.update(
        {
            "person_age": np.int32(41),
            "person_income": np.float32(45500.0),
            "person_emp_length": np.float64(3.5),
            "loan_amnt": np.int64(10000),
            "loan_int_rate": np.float32(12.5),
            "loan_percent_income": np.float64(0.22),
            "cb_person_cred_hist_length": np.int16(12),
        }
    )

    predictor.validate_input(customer)

    for field in NUMERICAL_FEATURES:
        if field in INTEGER_FEATURES:
            replacement: np.generic = np.int64(valid_customer()[field])
        else:
            replacement = np.float64(valid_customer()[field])
        predictor.validate_input(customer_with(field, replacement))


# ---------------------------------------------------------------------------
# Numerical ranges: inclusive minimum/maximum and invalid outside values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_minimum_boundary_accepted(predictor: CreditRiskPredictor, field: str) -> None:
    minimum, _ = NUMERICAL_BOUNDS[field]
    value: int | float
    value = int(minimum) if field in INTEGER_FEATURES else minimum
    predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_maximum_boundary_accepted(predictor: CreditRiskPredictor, field: str) -> None:
    _, maximum = NUMERICAL_BOUNDS[field]
    value: int | float
    value = int(maximum) if field in INTEGER_FEATURES else maximum
    predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_value_below_minimum_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    minimum, _ = NUMERICAL_BOUNDS[field]
    if field in INTEGER_FEATURES:
        value: int | float = int(minimum) - 1
    else:
        value = minimum - 0.001
        if field == "person_income" or field == "loan_amnt":
            value = 0.5
        elif field == "loan_int_rate":
            value = 0.001

    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", NUMERICAL_FEATURES)
def test_value_above_maximum_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    _, maximum = NUMERICAL_BOUNDS[field]
    if field in INTEGER_FEATURES:
        value: int | float = int(maximum) + 1
    else:
        value = maximum + 0.001

    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, value))


# ---------------------------------------------------------------------------
# Integer-semantic fields
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", sorted(INTEGER_FEATURES))
@pytest.mark.parametrize("value", [0, 1, 18, 41, 100, np.int32(41), np.int64(41)])
def test_integer_fields_accept_integer_values_in_range_only_when_in_bounds(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    minimum, maximum = NUMERICAL_BOUNDS[field]
    if minimum <= int(value) <= maximum:
        predictor.validate_input(customer_with(field, value))
    else:
        with pytest.raises(ValueError, match=field):
            predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", sorted(INTEGER_FEATURES))
def test_integer_fields_valid_integers_accepted(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    minimum, maximum = NUMERICAL_BOUNDS[field]
    in_range = int(minimum) + 1
    if in_range > maximum:
        in_range = int(minimum)
    predictor.validate_input(customer_with(field, in_range))
    predictor.validate_input(customer_with(field, np.int64(in_range)))


@pytest.mark.parametrize("field", sorted(INTEGER_FEATURES))
@pytest.mark.parametrize(
    "value",
    [
        1.5,
        18.5,
        41.5,
        41.0,
        41.0001,
        np.float64(41.5),
        np.float32(41.5),
        "41",
        "41.5",
        True,
        False,
        [41],
        {"value": 41},
    ],
)
def test_integer_fields_fractional_and_invalid_values_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises((TypeError, ValueError), match=field):
        predictor.validate_input(customer_with(field, value))


# ---------------------------------------------------------------------------
# Categorical validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
def test_every_supported_category_accepted(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    for category in SUPPORTED_CATEGORIES[field]:
        predictor.validate_input(customer_with(field, category))
        predictor.validate_input(customer_with(field, np.str_(category)))


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
def test_unknown_category_rejected(predictor: CreditRiskPredictor, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, "UNKNOWN_VALUE"))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_home_ownership", "own"),
        ("person_home_ownership", "OWN "),
        ("person_home_ownership", " OWN"),
        ("loan_intent", "personal"),
        ("loan_intent", "PERSONAL "),
        ("loan_grade", "a"),
        ("loan_grade", "G"),
        ("cb_person_default_on_file", "y"),
        ("cb_person_default_on_file", "YES"),
        ("cb_person_default_on_file", "NO"),
    ],
)
def test_unsupported_category_strings_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
@pytest.mark.parametrize(
    "value",
    [
        1,
        1.0,
        0,
        True,
        False,
        np.bool_(True),
        np.bool_(False),
        np.int64(1),
        np.float64(1.0),
        np.nan,
        np.inf,
        -np.inf,
        [],
        {},
        ["A"],
        {"value": "A"},
        b"A",
        object(),
        pd.NA,
        pd.NaT,
    ],
)
def test_wrong_categorical_data_types_rejected(
    predictor: CreditRiskPredictor,
    field: str,
    value: Any,
) -> None:
    with pytest.raises(TypeError, match=field):
        predictor.validate_input(customer_with(field, value))


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
def test_empty_categorical_values_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, ""))


@pytest.mark.parametrize("field", CATEGORICAL_FEATURES)
def test_missing_categorical_values_rejected(
    predictor: CreditRiskPredictor,
    field: str,
) -> None:
    customer = valid_customer()
    customer.pop(field)
    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer)

    with pytest.raises(ValueError, match=field):
        predictor.validate_input(customer_with(field, None))


# ---------------------------------------------------------------------------
# Rejection timing and regression checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("person_age", float("nan")),
        ("person_income", float("inf")),
        ("loan_amnt", True),
        ("loan_int_rate", "12.57"),
        ("person_age", -1),
        ("loan_grade", "NOT_A_GRADE"),
    ],
)
def test_invalid_inputs_rejected_before_feature_engineering(
    predictor: CreditRiskPredictor,
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: Any,
) -> None:
    called = False

    def forbidden_feature_engineering(*args: Any, **kwargs: Any) -> pd.DataFrame:
        nonlocal called
        called = True
        raise AssertionError("Feature engineering must not run for invalid input.")

    monkeypatch.setattr(
        predictor.builder,
        "engineer_domain_features",
        forbidden_feature_engineering,
    )

    with pytest.raises((TypeError, ValueError), match=field):
        predictor.predict(customer_with(field, value))

    assert called is False


def test_predictor_initializes_successfully(predictor: CreditRiskPredictor) -> None:
    assert predictor.expected_feature_count == 28
    assert len(predictor.expected_feature_names) == 28
    assert len(predictor.raw_features) == 11


def test_valid_existing_customer_output_unchanged(
    predictor: CreditRiskPredictor,
) -> None:
    result = predictor.predict(valid_customer())

    assert result == {
        "default_probability": pytest.approx(0.1633979, abs=1e-4),
        "risk_level": "LOW_RISK",
        "decision_threshold": pytest.approx(0.3),
    }


def test_valid_inputs_still_pass_expected_28_feature_contract(
    predictor: CreditRiskPredictor,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_predict_proba = predictor.model.predict_proba
    captured: dict[str, pd.DataFrame] = {}

    def capture_predict_proba(processed_data: pd.DataFrame) -> Any:
        captured["processed_data"] = processed_data.copy()
        return original_predict_proba(processed_data)

    monkeypatch.setattr(predictor.model, "predict_proba", capture_predict_proba)

    result = predictor.predict(valid_customer())

    processed_data = captured["processed_data"]
    assert processed_data.shape == (1, 28)
    assert processed_data.columns.tolist() == predictor.expected_feature_names
    assert processed_data.columns.tolist() == predictor._get_processed_feature_names()
    assert result["risk_level"] in {"LOW_RISK", "HIGH_RISK"}
