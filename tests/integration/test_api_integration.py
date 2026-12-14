"""End-to-end API tests using the real packaged model; no external services."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.services.api_client import APIConnectionError, CreditRiskAPIClient
from src.api.main import create_app
from src.api.schemas import SAMPLE_CUSTOMER


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"


def _file_hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def test_real_model_prediction_through_fastapi(sample_customer: dict[str, Any]) -> None:
    assert MODEL_BUNDLE_PATH.is_file()
    artifact_hash_before = _file_hash(MODEL_BUNDLE_PATH)

    application = create_app()

    with TestClient(application, raise_server_exceptions=False) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["model_artifact_available"] is True

        info = client.get("/model/info")
        assert info.status_code == 200
        metadata = info.json()
        assert metadata["model_type"] == "LogisticRegression"
        assert metadata["raw_feature_count"] == 11
        assert metadata["processed_feature_count"] == 28
        assert metadata["decision_threshold"] == pytest.approx(0.3)
        assert metadata["project_version"] == "0.1.0"

        response = client.post("/predict", json=sample_customer)
        assert response.status_code == 200

        result = response.json()
        assert result["default_probability"] == pytest.approx(0.1633979, abs=1e-4)
        assert result["risk_level"] == "LOW_RISK"
        assert result["decision_threshold"] == pytest.approx(0.3)

        invalid = dict(sample_customer)
        invalid["loan_grade"] = "Z"
        invalid_response = client.post("/predict", json=invalid)
        assert invalid_response.status_code == 422
        assert invalid_response.json()["error"]["code"] == "VALIDATION_ERROR"

        openapi = client.get("/openapi.json")
        docs = client.get("/docs")
        assert openapi.status_code == 200
        assert docs.status_code == 200
        assert openapi.json()["paths"]["/predict"]["post"]

    assert _file_hash(MODEL_BUNDLE_PATH) == artifact_hash_before


def test_api_client_offline_connection_error_is_clear() -> None:
    client = CreditRiskAPIClient(
        base_url="http://127.0.0.1:1",
        timeout=0.2,
    )

    try:
        with pytest.raises(APIConnectionError, match="Cannot connect|timed out"):
            client.predict(dict(SAMPLE_CUSTOMER))
    finally:
        client.close()
