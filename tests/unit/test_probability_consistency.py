"""Regression tests for raw-probability / risk-level consistency."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.components.charts import (
    BRAND_TEAL,
    RISK_RED,
    format_percentage_comparison,
    probability_gauge,
    probability_vs_threshold,
)
from app.components.prediction_result import render_prediction_result
from src.api.dependencies import get_predictor
from src.api.main import create_app
from src.api.schemas import SAMPLE_CUSTOMER, PredictionResponse, RiskLevel
from src.inference.predict import CreditRiskPredictor

BOUNDARY_PROBABILITIES = [
    0.39994,
    0.39996,
    0.40000,
    0.40004,
    0.40006,
]


@pytest.fixture(scope="module")
def predictor() -> CreditRiskPredictor:
    return CreditRiskPredictor(bundle_path="models/credit_risk_model_bundle.joblib")


def expected_risk(probability: float, threshold: float) -> RiskLevel:
    return RiskLevel.HIGH_RISK if probability >= threshold else RiskLevel.LOW_RISK


def prediction_response(probability: float, threshold: float = 0.4) -> PredictionResponse:
    return PredictionResponse(
        default_probability=probability,
        risk_level=expected_risk(probability, threshold),
        decision_threshold=threshold,
    )


def inference_at_probability(
    predictor: CreditRiskPredictor,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
    threshold: float,
) -> dict[str, Any]:
    def fake_predict_proba(processed_data: Any) -> np.ndarray:
        return np.array([[1.0 - probability, probability]], dtype=float)

    monkeypatch.setattr(predictor, "threshold", threshold)
    monkeypatch.setattr(predictor.model, "predict_proba", fake_predict_proba)
    if predictor.calibrator is not None:
        # These tests exercise probability/risk boundary logic, not Platt fit.
        monkeypatch.setattr(
            predictor.calibrator,
            "transform",
            lambda probabilities: np.asarray(probabilities, dtype=float),
        )
    return predictor.predict(dict(SAMPLE_CUSTOMER))


# ---------------------------------------------------------------------------
# Inference + API
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probability", BOUNDARY_PROBABILITIES)
def test_inference_full_precision_raw_probability_and_risk_at_0_4(
    predictor: CreditRiskPredictor,
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
) -> None:
    threshold = 0.4
    result = inference_at_probability(predictor, monkeypatch, probability, threshold)
    risk = expected_risk(probability, threshold).value

    assert result == {
        "default_probability": probability,
        "risk_level": risk,
        "decision_threshold": threshold,
    }
    assert result["default_probability"] == probability
    assert result["risk_level"] == risk
    assert result["decision_threshold"] == threshold


@pytest.mark.parametrize("threshold", [0.4, 0.3, 0.55])
@pytest.mark.parametrize("offset", [-0.00006, -0.00004, 0.0, 0.00004, 0.00006])
def test_inference_rounding_boundaries_at_configurable_thresholds(
    predictor: CreditRiskPredictor,
    monkeypatch: pytest.MonkeyPatch,
    threshold: float,
    offset: float,
) -> None:
    """Exercise threshold-relative boundaries at configured thresholds."""

    probability = threshold + offset
    assert 0.0 <= probability <= 1.0

    result = inference_at_probability(predictor, monkeypatch, probability, threshold)
    risk = expected_risk(probability, threshold).value
    assert result["default_probability"] == probability
    assert result["risk_level"] == risk
    assert result["decision_threshold"] == threshold


@pytest.mark.parametrize("probability", BOUNDARY_PROBABILITIES)
def test_api_serialization_does_not_round_or_change_consistent_pair(probability: float) -> None:
    response = prediction_response(probability, 0.4)
    serialized = response.model_dump(mode="json")

    assert serialized == {
        "default_probability": probability,
        "risk_level": expected_risk(probability, 0.4).value,
        "decision_threshold": 0.4,
    }


def test_api_rejects_contradictory_probability_risk_pairs() -> None:
    contradictions = [
        (0.39996, RiskLevel.HIGH_RISK, 0.4),
        (0.4, RiskLevel.LOW_RISK, 0.4),
        (0.40004, RiskLevel.LOW_RISK, 0.4),
        (0.3, RiskLevel.HIGH_RISK, 0.4),
    ]
    for probability, risk_level, threshold in contradictions:
        with pytest.raises(ValidationError):
            PredictionResponse(
                default_probability=probability,
                risk_level=risk_level,
                decision_threshold=threshold,
            )


@pytest.mark.parametrize("probability", BOUNDARY_PROBABILITIES)
def test_fastapi_predict_serialization_preserves_raw_probability(probability: float) -> None:
    threshold = 0.4

    class BoundaryPredictor:
        def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
            return {
                "default_probability": probability,
                "risk_level": expected_risk(probability, threshold).value,
                "decision_threshold": threshold,
            }

    application = create_app()
    application.dependency_overrides[get_predictor] = lambda: BoundaryPredictor()
    client = TestClient(application, raise_server_exceptions=False)

    response = client.post("/predict", json=dict(SAMPLE_CUSTOMER))
    assert response.status_code == 200, response.text
    assert response.json() == {
        "default_probability": probability,
        "risk_level": expected_risk(probability, threshold).value,
        "decision_threshold": threshold,
    }


# ---------------------------------------------------------------------------
# Streamlit / chart presentation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("probability", BOUNDARY_PROBABILITIES)
def test_streamlit_metric_explanation_and_chart_inputs(
    monkeypatch: pytest.MonkeyPatch,
    probability: float,
) -> None:
    threshold = 0.4
    prediction = prediction_response(probability, threshold)
    rendered_markdown: list[str] = []
    rendered_metrics: dict[str, str] = {}
    rendered_charts: list[tuple[str, tuple[Any, ...]]] = []

    def capture_markdown(value: str, *args: Any, **kwargs: Any) -> None:
        rendered_markdown.append(value)

    def capture_metric(label: str, value: str, *args: Any, **kwargs: Any) -> None:
        rendered_metrics[label] = value

    def capture_chart(figure: Any, *args: Any, **kwargs: Any) -> None:
        rendered_charts.append(("chart", args))

    # Capture actual chart construction arguments independently of rendering.
    gauge_inputs: list[tuple[float, float]] = []
    comparison_inputs: list[tuple[float, float]] = []

    def fake_gauge(probability_arg: float, threshold_arg: float) -> object:
        gauge_inputs.append((probability_arg, threshold_arg))
        return object()

    def fake_comparison(probability_arg: float, threshold_arg: float) -> object:
        comparison_inputs.append((probability_arg, threshold_arg))
        return object()

    monkeypatch.setattr("app.components.prediction_result.st.markdown", capture_markdown)
    monkeypatch.setattr("app.components.prediction_result.st.metric", capture_metric)
    monkeypatch.setattr("app.components.prediction_result.st.caption", lambda *a, **k: None)
    monkeypatch.setattr("app.components.prediction_result.st.plotly_chart", capture_chart)
    monkeypatch.setattr("app.components.prediction_result.probability_gauge", fake_gauge)
    monkeypatch.setattr("app.components.prediction_result.probability_vs_threshold", fake_comparison)

    render_prediction_result(prediction)
    output = "\n".join(rendered_markdown)

    formatted_probability, formatted_threshold = format_percentage_comparison(probability, threshold)

    assert rendered_metrics["Default Probability"] == formatted_probability
    assert rendered_metrics["Decision Threshold"] == formatted_threshold
    assert rendered_metrics["Risk Classification"] == prediction.risk_level.value
    assert rendered_metrics["Risk Classification"] == expected_risk(probability, threshold).value
    assert formatted_probability in output
    assert formatted_threshold in output
    assert gauge_inputs == [(probability, threshold)]
    assert comparison_inputs == [(probability, threshold)]

    if prediction.risk_level is RiskLevel.HIGH_RISK:
        assert "at or above" in output
    else:
        assert "is below" in output


@pytest.mark.parametrize("probability", BOUNDARY_PROBABILITIES)
def test_probability_vs_threshold_display_does_not_change_raw_classification(probability: float) -> None:
    threshold = 0.4
    figure = probability_vs_threshold(probability, threshold)
    bar = figure.data[0]

    assert list(bar.y) == [probability * 100, threshold * 100]
    expected_probability, expected_threshold = format_percentage_comparison(probability, threshold)
    assert bar.text[0] == expected_probability
    assert bar.text[1] == expected_threshold

    expected_color = RISK_RED if probability >= threshold else BRAND_TEAL
    assert bar.marker.color[0] == expected_color


def test_probability_gauge_receives_unrounded_value_and_threshold() -> None:
    probability = 0.39996
    threshold = 0.4
    figure = probability_gauge(probability, threshold)
    indicator = figure.data[0]

    assert indicator.value == probability * 100
    assert indicator.gauge.threshold.value == threshold * 100
    assert indicator.value < indicator.gauge.threshold.value
    assert indicator.number.valueformat == ".4f"


def test_existing_valid_output_remains_consistent(predictor: CreditRiskPredictor) -> None:
    result = predictor.predict(dict(SAMPLE_CUSTOMER))
    response = PredictionResponse.model_validate(result)
    assert response.default_probability == pytest.approx(0.1633979, abs=1e-4)
