"""Calibrated model loading, prediction, packaging, and FastAPI tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app
from src.api.schemas import SAMPLE_CUSTOMER
from src.inference.predict import CreditRiskPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"


def test_production_bundle_contains_required_model_and_metadata() -> None:
    assert MODEL_BUNDLE_PATH.is_file()

    bundle: dict[str, Any] = joblib.load(MODEL_BUNDLE_PATH)

    required = {
        "model",
        "preprocessor",
        "calibrator",
        "decision_threshold",
        "raw_features",
        "numerical_features",
        "categorical_features",
        "added_numerical_features",
        "feature_metadata",
        "model_metadata",
    }

    assert required.issubset(bundle.keys())
    assert bundle["calibrator"] is not None
    assert bundle["calibrator"].is_fitted
    assert 0.0 < float(bundle["decision_threshold"]) < 1.0
    assert len(bundle["raw_features"]) == 11
    assert bundle["model"].n_features_in_ == bundle["model_feature_count"] == 28
    assert bundle["preprocessor"].get_feature_names_out().shape[0] == 28


def test_calibrated_artifact_is_saved_separately() -> None:
    calibrator_path = PROJECT_ROOT / "models" / "probability_calibrator.joblib"

    assert calibrator_path.is_file()

    calibrator = joblib.load(calibrator_path)
    sample = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    transformed = calibrator.transform(sample)

    assert transformed.shape == sample.shape
    assert np.isfinite(transformed).all()


def test_predictor_applies_fitted_calibrator_before_bundle_threshold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictor = CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)
    predictor.threshold = 0.5

    processed = np.zeros((1, predictor.expected_feature_count), dtype=float)

    monkeypatch.setattr(predictor.preprocessor, "transform", lambda data: processed)
    monkeypatch.setattr(
        predictor.model,
        "predict_proba",
        lambda data: np.array([[0.8, 0.2]], dtype=float),
    )
    assert predictor.calibrator is not None
    monkeypatch.setattr(
        predictor.calibrator,
        "transform",
        lambda probabilities: np.array([0.4999]),
    )

    result = predictor.predict(dict(SAMPLE_CUSTOMER))

    assert result["default_probability"] == pytest.approx(0.4999)
    assert result["decision_threshold"] == pytest.approx(0.5)
    assert result["risk_level"] == "LOW_RISK"

    monkeypatch.setattr(
        predictor.calibrator,
        "transform",
        lambda probabilities: np.array([0.5001]),
    )
    result = predictor.predict(dict(SAMPLE_CUSTOMER))
    assert result["risk_level"] == "HIGH_RISK"


def test_predictor_rejects_invalid_calibrator_output(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)
    processed = np.zeros((1, predictor.expected_feature_count), dtype=float)

    monkeypatch.setattr(predictor.preprocessor, "transform", lambda data: processed)
    monkeypatch.setattr(
        predictor.model,
        "predict_proba",
        lambda data: np.array([[0.5, 0.5]], dtype=float),
    )
    assert predictor.calibrator is not None
    monkeypatch.setattr(
        predictor.calibrator,
        "transform",
        lambda probabilities: np.array([np.nan]),
    )

    with pytest.raises(ValueError, match="non-finite"):
        predictor.predict(dict(SAMPLE_CUSTOMER))


def test_fastapi_uses_calibrated_probability_and_bundle_threshold() -> None:
    """Verify API passthrough of calibrated outputs without bypassing schemas."""

    from src.api.dependencies import get_predictor

    class CalibratedPredictor:
        def __init__(self) -> None:
            self.received: list[dict[str, Any]] = []

        def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
            self.received.append(customer_data)
            probability = 0.3
            threshold = 0.25
            return {
                "default_probability": probability,
                "risk_level": "HIGH_RISK" if probability >= threshold else "LOW_RISK",
                "decision_threshold": threshold,
            }

    predictor = CalibratedPredictor()
    application = create_app()
    application.dependency_overrides[get_predictor] = lambda: predictor

    with TestClient(application, raise_server_exceptions=False) as client:
        response = client.post("/predict", json=dict(SAMPLE_CUSTOMER))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["default_probability"] == pytest.approx(0.3)
    assert body["decision_threshold"] == pytest.approx(0.25)
    assert body["risk_level"] == "HIGH_RISK"
    assert set(predictor.received[0]) == set(SAMPLE_CUSTOMER)
