"""Frontend rendering primitives that do not require a running server."""

from __future__ import annotations

import pytest

from app.components.charts import probability_gauge, probability_vs_threshold, risk_classification_chart
from app.components.input_form import validate_customer_input
from src.api.schemas import CATEGORICAL_OPTIONS, SAMPLE_CUSTOMER


def test_probability_gauge_reflects_actual_response() -> None:
    figure = probability_gauge(0.2439, 0.4)

    indicator = figure.data[0]
    assert indicator.value == pytest.approx(24.39)
    assert indicator.gauge.threshold.value == pytest.approx(40.0)
    assert indicator.gauge.axis.range == (0, 100)


def test_probability_vs_threshold_reflects_actual_response() -> None:
    figure = probability_vs_threshold(0.2439, 0.4)

    bar = figure.data[0]
    assert list(bar.y) == pytest.approx([24.39, 40.0])
    assert bar.text == ("24.39%", "40.00%")


def test_risk_classification_chart_uses_response_probability_and_threshold() -> None:
    high_risk = risk_classification_chart(0.61, 0.4)
    low_risk = risk_classification_chart(0.24, 0.4)

    assert high_risk.layout.title.text == "Classification: HIGH_RISK"
    assert low_risk.layout.title.text == "Classification: LOW_RISK"
    assert list(high_risk.data[0].x) == [61.0]
    assert list(low_risk.data[0].x) == [24.0]


def test_charts_reject_invalid_probability_values() -> None:
    with pytest.raises(ValueError):
        probability_gauge(1.5, 0.4)

    with pytest.raises(ValueError):
        probability_vs_threshold(0.2, -0.1)


def test_form_validation_accepts_supported_sample() -> None:
    customer = dict(SAMPLE_CUSTOMER)
    customer.update(
        {
            "person_age": 41,
            "person_income": 45500.0,
            "person_emp_length": 3.0,
            "loan_amnt": 10000.0,
            "loan_int_rate": 12.57,
            "loan_percent_income": 0.22,
            "cb_person_cred_hist_length": 12,
        }
    )

    assert validate_customer_input(customer) == []


def test_form_validation_rejects_missing_invalid_and_unknown_values() -> None:
    customer = dict(SAMPLE_CUSTOMER)
    customer["person_age"] = -1
    customer["person_income"] = float("nan")
    customer["loan_grade"] = "Z"
    customer["person_home_ownership"] = "PALACE"

    errors = validate_customer_input(customer)

    assert len(errors) >= 4
    assert any("Age" in error for error in errors)
    assert any("Annual Income" in error for error in errors)
    assert any("Loan Grade" in error for error in errors)
    assert any("Home Ownership" in error for error in errors)


def test_categorical_form_options_are_supported_values() -> None:
    assert CATEGORICAL_OPTIONS == {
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


def test_categorical_form_options_match_actual_preprocessor() -> None:
    """Streamlit choices cannot drift from the fitted model's categories."""

    import joblib
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[2]
    bundle_path = project_root / "models" / "credit_risk_model_bundle.joblib"
    bundle = joblib.load(bundle_path)

    preprocessor = bundle["preprocessor"]
    categorical_features = list(bundle["categorical_features"])
    categorical_pipeline = preprocessor.named_transformers_["cat"]
    encoder = categorical_pipeline.named_steps["onehot"]

    fitted_categories = {
        feature: [str(value) for value in categories]
        for feature, categories in zip(categorical_features, encoder.categories_)
    }

    assert CATEGORICAL_OPTIONS == {
        feature: sorted(categories)
        for feature, categories in fitted_categories.items()
    }
