"""FastAPI dependency injection and predictor construction."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

from fastapi import Depends, Request

from src.api.exceptions import ModelNotReadyError
from src.inference.predict import CreditRiskPredictor


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_BUNDLE_PATH: Path = (
    PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"
)

CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"


def model_artifact_available() -> bool:
    """Return whether the serialized model bundle exists (no paths exposed)."""

    return MODEL_BUNDLE_PATH.is_file()


def build_predictor() -> CreditRiskPredictor:
    """Construct a single predictor from the packaged model bundle.

    The predictor reads configuration itself; ``load_config`` resolves
    project-root fallbacks. We pass an absolute, repository-relative model
    location (computed from this file, never a machine-specific path).
    """

    return CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)


def get_predictor(request: Request) -> CreditRiskPredictor:
    """Return the application-scoped predictor loaded once at startup.

    FastAPI's ``Depends`` uses this callable; tests can replace it with
    ``app.dependency_overrides[get_predictor]``.
    """

    predictor = getattr(request.app.state, "predictor", None)

    if predictor is None:
        raise ModelNotReadyError(
            "Prediction model is not ready. Try again after model loading "
            "completes, or check service health."
        )

    return predictor


PredictorDependency = Annotated[CreditRiskPredictor, Depends(get_predictor)]
