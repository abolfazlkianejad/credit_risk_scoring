"""PredictionResponse schema and probability/rounding contract tests."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.components.charts import format_percentage_comparison
from src.api.dependencies import get_predictor
from src.api.main import create_app
from src.api.schemas import SAMPLE_CUSTOMER, PredictionResponse, RiskLevel


def _response(probability: float, threshold: float = 0.4) -> PredictionResponse:
    return PredictionResponse(
        default_probability=probability,
        risk_level=(
            RiskLevel.HIGH_RISK if probability >= threshold else RiskLevel.LOW_RISK
        ),
        decision_threshold=threshold,
    )


@pytest.mark.parametrize("probability", [0.0, 0.2439150861, 0.4, 1.0])
def test_prediction_response_accepts_valid_probabilities(probability: float) -> None:
    response = _response(probability)
    assert response.default_probability == probability
    assert response.decision_threshold == 0.4


@pytest.mark.parametrize(
    "probability",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.0001,
        1.0001,
    ],
)
def test_prediction_response_rejects_non_finite_or_out_of_range_probability(
    probability: float,
) -> None:
    with pytest.raises(ValidationError):
        _response(probability)


@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        1.0,
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ],
)
def test_prediction_response_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(ValidationError):
        PredictionResponse(
            default_probability=0.2,
            risk_level=RiskLevel.LOW_RISK,
            decision_threshold=threshold,
        )


@pytest.mark.parametrize("risk_level", ["LOW", "HIGH", "MEDIUM", ""])
def test_prediction_response_rejects_invalid_risk_level(risk_level: str) -> None:
    with pytest.raises(ValidationError):
        PredictionResponse.model_validate(
            {
                "default_probability": 0.2,
                "risk_level": risk_level,
                "decision_threshold": 0.3,
            }
        )


@pytest.mark.parametrize(
    ("probability", "risk_level", "threshold"),
    [
        (0.3999, RiskLevel.HIGH_RISK, 0.4),
        (0.4, RiskLevel.LOW_RISK, 0.4),
        (0.4001, RiskLevel.LOW_RISK, 0.4),
        (0.3, RiskLevel.HIGH_RISK, 0.4),
        (0.7, RiskLevel.LOW_RISK, 0.4),
    ],
)
def test_prediction_response_rejects_inconsistent_classification(
    probability: float,
    risk_level: RiskLevel,
    threshold: float,
) -> None:
    with pytest.raises(ValidationError, match="contradicts"):
        PredictionResponse(
            default_probability=probability,
            risk_level=risk_level,
            decision_threshold=threshold,
        )


@pytest.mark.parametrize("threshold", [0.3, 0.4])
@pytest.mark.parametrize("offset", [-0.00006, -0.00004, 0.0, 0.00004, 0.00006])
def test_display_formatting_never_contradicts_raw_classification(
    threshold: float,
    offset: float,
) -> None:
    probability = threshold + offset
    assert 0.0 <= probability <= 1.0

    formatted_probability, formatted_threshold = format_percentage_comparison(
        probability,
        threshold,
    )

    raw_high_risk = probability >= threshold
    displayed_high_risk = float(formatted_probability.rstrip("%")) >= float(
        formatted_threshold.rstrip("%")
    )

    assert raw_high_risk == displayed_high_risk


def test_api_round_trip_preserves_boundary_probability_at_0_4() -> None:
    """The API returns full precision; only the UI formats for display."""

    probabilities = [0.39994, 0.4, 0.40006]

    class BoundaryPredictor:
        def __init__(self) -> None:
            self.index = 0

        def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
            probability = probabilities[self.index]
            self.index += 1
            threshold = 0.4
            return {
                "default_probability": probability,
                "risk_level": (
                    "HIGH_RISK" if probability >= threshold else "LOW_RISK"
                ),
                "decision_threshold": threshold,
            }

    predictor = BoundaryPredictor()
    application = create_app()
    application.dependency_overrides[get_predictor] = lambda: predictor

    with TestClient(application, raise_server_exceptions=False) as client:
        for probability in probabilities:
            response = client.post("/predict", json=dict(SAMPLE_CUSTOMER))
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["default_probability"] == probability
            assert body["decision_threshold"] == 0.4
            assert body["risk_level"] == (
                "HIGH_RISK" if probability >= 0.4 else "LOW_RISK"
            )
