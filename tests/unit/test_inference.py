"""Inference schema, artifact, preprocessing, and threshold tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import pytest

from src.inference.predict import CreditRiskPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"

RAW_NUMERICAL_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]

RAW_CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]

RAW_FEATURES = RAW_NUMERICAL_FEATURES + RAW_CATEGORICAL_FEATURES
ADDED_NUMERICAL_FEATURES = [
    "loan_to_income_ratio",
    "loan_per_emp_year",
    "risk_burden_index",
]


@pytest.fixture(scope="module")
def predictor() -> CreditRiskPredictor:
    assert MODEL_BUNDLE_PATH.is_file(), "Packaged model bundle is required."
    return CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)


def test_model_bundle_has_actual_required_keys() -> None:
    bundle: dict[str, Any] = joblib.load(MODEL_BUNDLE_PATH)

    required_keys = {
        "model",
        "preprocessor",
        "decision_threshold",
        "raw_features",
        "numerical_features",
        "categorical_features",
        "added_numerical_features",
        "model_feature_count",
        "preprocessor_feature_count",
        "project_version",
    }

    assert required_keys.issubset(bundle.keys())
    assert "threshold" not in bundle or bundle.get("threshold") is None
    assert len(bundle["raw_features"]) == 11
    assert len(bundle["numerical_features"]) == 7
    assert len(bundle["categorical_features"]) == 4
    assert len(bundle["added_numerical_features"]) == 3


def test_feature_schema_remains_consistent(predictor: CreditRiskPredictor) -> None:
    assert predictor.raw_features == predictor.artifact["raw_features"]
    assert set(predictor.raw_features) == set(RAW_FEATURES)
    assert len(predictor.raw_features) == 11

    assert predictor.numerical_features == RAW_NUMERICAL_FEATURES
    assert predictor.categorical_features == RAW_CATEGORICAL_FEATURES
    assert predictor.added_numerical_features == ADDED_NUMERICAL_FEATURES
    assert predictor.processed_numerical_features == (
        RAW_NUMERICAL_FEATURES + ADDED_NUMERICAL_FEATURES
    )

    assert predictor._get_processed_feature_names() == predictor.expected_feature_names
    assert predictor.expected_feature_names == predictor.model.feature_names_in_.tolist()

    assert len(predictor._get_processed_feature_names()) == 28


def test_model_receives_exactly_28_processed_features(
    predictor: CreditRiskPredictor,
    sample_customer: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_predict_proba = predictor.model.predict_proba
    captured: dict[str, pd.DataFrame] = {}

    def capture_predict_proba(processed_data: pd.DataFrame) -> Any:
        assert isinstance(processed_data, pd.DataFrame)
        captured["processed_data"] = processed_data.copy()
        return original_predict_proba(processed_data)

    monkeypatch.setattr(predictor.model, "predict_proba", capture_predict_proba)

    prediction = predictor.predict(sample_customer)

    processed_data = captured["processed_data"]
    assert processed_data.shape == (1, 28)
    assert processed_data.shape[1] == predictor.expected_feature_count == 28
    assert processed_data.columns.tolist() == predictor.expected_feature_names
    assert processed_data.columns.tolist() == predictor._get_processed_feature_names()

    assert set(prediction) == {
        "default_probability",
        "risk_level",
        "decision_threshold",
    }


def test_decision_threshold_comes_from_actual_bundle(
    predictor: CreditRiskPredictor,
    sample_customer: dict[str, Any],
) -> None:
    bundle: dict[str, Any] = joblib.load(MODEL_BUNDLE_PATH)
    bundled_threshold = float(bundle["decision_threshold"])

    assert "threshold" not in bundle
    assert bundled_threshold == pytest.approx(0.3)
    assert predictor.threshold == pytest.approx(bundled_threshold)
    assert predictor.threshold == pytest.approx(float(bundle["decision_threshold"]))

    result = predictor.predict(sample_customer)
    assert result["decision_threshold"] == pytest.approx(bundled_threshold)

    expected_risk_level = (
        "HIGH_RISK"
        if result["default_probability"] >= bundled_threshold
        else "LOW_RISK"
    )
    assert result["risk_level"] == expected_risk_level


def test_no_preprocessing_refitting_during_inference(
    predictor: CreditRiskPredictor,
    sample_customer: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden_refit(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("Inference must not refit preprocessing.")

    # CreditRiskPredictor only calls transform(); all fitting was done during
    # model training and the fitted preprocessor was loaded from the bundle.
    monkeypatch.setattr(predictor.preprocessor, "fit", forbidden_refit, raising=False)
    monkeypatch.setattr(
        predictor.preprocessor,
        "fit_transform",
        forbidden_refit,
        raising=False,
    )
    monkeypatch.setattr(
        predictor.preprocessor,
        "partial_fit",
        forbidden_refit,
        raising=False,
    )

    result = predictor.predict(sample_customer)

    assert result["default_probability"] >= 0.0
    assert result["default_probability"] <= 1.0
    assert result["risk_level"] in {"LOW_RISK", "HIGH_RISK"}


def test_domain_features_do_not_leak_into_raw_input_requirements(
    predictor: CreditRiskPredictor,
) -> None:
    assert len(predictor.raw_features) == 11
    assert "loan_to_income_ratio" not in predictor.raw_features
    assert "loan_per_emp_year" not in predictor.raw_features
    assert "risk_burden_index" not in predictor.raw_features


def test_existing_sample_customer_prediction(
    predictor: CreditRiskPredictor,
    sample_customer: dict[str, Any],
) -> None:
    result = predictor.predict(sample_customer)

    assert result["default_probability"] == pytest.approx(0.1633979, abs=1e-4)
    assert result["risk_level"] == "LOW_RISK"
    assert result["decision_threshold"] == pytest.approx(0.3)
