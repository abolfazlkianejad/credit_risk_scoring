"""Optional server-to-server BFF token enforcement on the FastAPI service."""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import main
from src.api.dependencies import get_predictor
from src.api.schemas import SAMPLE_CUSTOMER


@pytest.fixture
def auth_client(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Build an app with BFF token enforcement enabled."""

    class Predictor:
        model = object()
        artifact: dict[str, Any] = {"project_version": "0.1.0-test"}
        raw_features = list(SAMPLE_CUSTOMER)
        expected_feature_count = 28
        threshold = 0.3

        def predict(self, customer_data: dict[str, Any]) -> dict[str, Any]:
            return {
                "default_probability": 0.1633979039,
                "risk_level": "LOW_RISK",
                "decision_threshold": 0.3,
            }

    monkeypatch.setenv("BFF_UPSTREAM_TOKEN", "a-secure-shared-secret")
    monkeypatch.setattr(main, "build_predictor", lambda: Predictor())
    application = main.create_app()
    application.dependency_overrides[get_predictor] = lambda: Predictor()

    with TestClient(application, raise_server_exceptions=False) as client:
        yield client

    application.dependency_overrides.clear()


def test_docs_are_public_without_token(auth_client: TestClient) -> None:
    assert auth_client.get("/").status_code == 200
    assert auth_client.get("/docs").status_code == 200
    assert auth_client.get("/openapi.json").status_code == 200


def test_api_endpoints_require_token(auth_client: TestClient) -> None:
    for response in (
        auth_client.get("/health"),
        auth_client.get("/model/info"),
        auth_client.post("/predict", json=dict(SAMPLE_CUSTOMER)),
    ):
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_correct_token_allows_prediction(auth_client: TestClient) -> None:
    headers = {"X-BFF-Token": "a-secure-shared-secret"}

    health = auth_client.get("/health", headers=headers)
    assert health.status_code == 200

    response = auth_client.post(
        "/predict",
        json=dict(SAMPLE_CUSTOMER),
        headers=headers,
    )
    assert response.status_code == 200
    body = response.json()
    assert body["default_probability"] == pytest.approx(0.1633979039)
    assert body["decision_threshold"] == pytest.approx(0.3)
    assert body["risk_level"] == "LOW_RISK"


def test_wrong_token_is_rejected(auth_client: TestClient) -> None:
    response = auth_client.get("/health", headers={"X-BFF-Token": "wrong"})
    assert response.status_code == 401
