"""End-to-end consistency of the single canonical decision threshold."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from src.api.main import create_app
from src.api.schemas import SAMPLE_CUSTOMER
from src.evaluation.thresholds import load_selected_threshold
from src.inference.predict import CreditRiskPredictor

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_BUNDLE_PATH = PROJECT_ROOT / "models" / "credit_risk_model_bundle.joblib"
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
STREAMLIT_APP = PROJECT_ROOT / "app" / "streamlit_app.py"


def test_selected_threshold_report_records_governance_metadata() -> None:
    threshold, metadata = load_selected_threshold(METRICS_DIR)

    assert 0.0 < threshold < 1.0
    assert metadata["source"] == "training_oof_calibrated"
    assert metadata["selection_metric"] == "f1"
    assert metadata["positive_class"].startswith("default")
    assert metadata["oof_strategy"] == "StratifiedKFold"
    assert metadata["oof_folds"] == 5
    assert metadata["random_state"] == 42
    assert metadata["model_identifier"]
    assert metadata["dataset_identifier"] == "train_split"


def test_threshold_is_identical_in_evaluation_packaging_and_inference() -> None:
    selected, _ = load_selected_threshold(METRICS_DIR)

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    assert bundle["decision_threshold"] == pytest.approx(selected)
    assert bundle["threshold_metadata"]["selected_threshold"] == pytest.approx(selected)
    assert bundle["model_metadata"]["decision_threshold"] == pytest.approx(selected)

    predictor = CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)
    assert predictor.threshold == pytest.approx(selected)

    prediction = predictor.predict(dict(SAMPLE_CUSTOMER))
    assert prediction["decision_threshold"] == pytest.approx(selected)
    assert prediction["risk_level"] == (
        "HIGH_RISK"
        if prediction["default_probability"] >= selected
        else "LOW_RISK"
    )

    final_report = json.loads(
        (METRICS_DIR / "final_model_evaluation.json").read_text(encoding="utf-8")
    )
    assert final_report["metadata"]["decision_threshold"] == pytest.approx(selected)
    assert final_report["decision_threshold"] == pytest.approx(selected)

    threshold_report = json.loads(
        (METRICS_DIR / "threshold_analysis.json").read_text(encoding="utf-8")
    )
    assert threshold_report["selected_threshold"] == pytest.approx(selected)


def test_fastapi_reports_the_same_threshold() -> None:
    selected, _ = load_selected_threshold(METRICS_DIR)
    application = create_app()

    with TestClient(application, raise_server_exceptions=False) as client:
        info = client.get("/model/info")
        assert info.status_code == 200
        assert info.json()["decision_threshold"] == pytest.approx(selected)

        response = client.post("/predict", json=dict(SAMPLE_CUSTOMER))
        assert response.status_code == 200
        body = response.json()
        assert body["decision_threshold"] == pytest.approx(selected)
        assert body["risk_level"] == (
            "HIGH_RISK"
            if body["default_probability"] >= selected
            else "LOW_RISK"
        )


def test_streamlit_renders_the_same_threshold_from_prediction_state() -> None:
    selected, _ = load_selected_threshold(METRICS_DIR)
    predictor = CreditRiskPredictor(bundle_path=MODEL_BUNDLE_PATH)
    prediction = predictor.predict(dict(SAMPLE_CUSTOMER))

    app_test = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    app_test.session_state["last_prediction"] = prediction
    app_test.session_state["prediction_error"] = None
    app_test.run(timeout=30)

    assert len(app_test.exception) == 0

    metrics = {metric.label: metric.value for metric in app_test.metric}
    assert metrics["Decision Threshold"] == f"{selected * 100:.2f}%"
    assert metrics["Risk Classification"] == prediction["risk_level"]
    assert metrics["Default Probability"] == (
        f"{prediction['default_probability'] * 100:.2f}%"
    )


def test_threshold_constants_are_not_duplicated_in_consumers() -> None:
    import inspect

    from src.models import evaluate_final_model, package_model

    for module in (evaluate_final_model, package_model):
        source = inspect.getsource(module)
        assert "DEFAULT_DECISION_THRESHOLD" not in source
        assert "= 0.40" not in source
        assert "= 0.4\n" not in source
