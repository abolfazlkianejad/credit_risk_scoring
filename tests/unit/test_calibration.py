"""Tests for Platt calibration fitting, transformation, and isolation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.calibration import PlattCalibrator
from src.models import calibrate_model
from src.models.oof import generate_oof_probabilities


def _separable_calibration_data(n_samples: int = 400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    y = np.array([0, 1] * (n_samples // 2), dtype=int)
    rng.shuffle(y)

    raw = np.where(y == 1, 0.72, 0.28).astype(float)
    noise = rng.normal(0.0, 0.18, size=n_samples)
    raw = np.clip(raw + noise, 0.001, 0.999)

    return raw, y


def test_platt_calibrator_fits_monotonic_probability_mapping() -> None:
    raw, y = _separable_calibration_data()

    calibrator = PlattCalibrator(random_state=42)
    returned = calibrator.fit(raw, y)

    assert returned is calibrator
    assert calibrator.is_fitted
    assert calibrator.slope_ is not None and calibrator.slope_ > 0
    assert calibrator.intercept_ is not None
    assert calibrator.n_fit_samples_ == len(y)
    assert calibrator.fit_positive_rate_ == pytest.approx(y.mean())

    grid = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    transformed = calibrator.transform(grid)

    assert transformed.shape == grid.shape
    assert np.isfinite(transformed).all()
    assert ((0.0 <= transformed) & (transformed <= 1.0)).all()
    assert np.all(np.diff(transformed) >= -1e-12)

    metadata = calibrator.metadata()
    assert metadata["method"] == "platt_scaling"
    assert metadata["fitted"] is True
    assert metadata["slope"] == pytest.approx(calibrator.slope_)


def test_platt_calibrator_is_serializable_separate_artifact(tmp_path: Path) -> None:
    raw, y = _separable_calibration_data(200)
    calibrator = PlattCalibrator().fit(raw, y)

    path = tmp_path / "probability_calibrator.joblib"
    joblib.dump(calibrator, path)
    loaded = joblib.load(path)

    sample = np.array([0.1, 0.5, 0.9])
    np.testing.assert_allclose(loaded.transform(sample), calibrator.transform(sample))


def test_platt_calibrator_input_validation_and_unfitted_transform() -> None:
    calibrator = PlattCalibrator()

    with pytest.raises(RuntimeError, match="must be fitted"):
        calibrator.transform(np.array([0.5]))

    raw, y = _separable_calibration_data(40)

    with pytest.raises(ValueError, match="same length"):
        calibrator.fit(raw[:-1], y)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calibrator.fit(raw * 1.5, y)
    with pytest.raises(ValueError, match="finite"):
        calibrator.fit(np.where(y == 1, np.nan, raw), y)
    with pytest.raises(ValueError, match="both default and non-default"):
        calibrator.fit(raw, np.zeros(len(raw), dtype=int))


def test_platt_scaling_does_not_change_ranking() -> None:
    raw, y = _separable_calibration_data(600)
    calibrator = PlattCalibrator().fit(raw, y)
    calibrated = calibrator.transform(raw)

    raw_order = np.argsort(np.argsort(raw))
    calibrated_order = np.argsort(np.argsort(calibrated))
    np.testing.assert_array_equal(raw_order, calibrated_order)


def test_calibration_workflow_uses_only_training_oof_and_shared_preprocessing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test calibrate_model wiring without fitting a slow production model."""

    n_samples = 60
    y = pd.Series([0, 1] * (n_samples // 2), name="loan_status")
    X = pd.DataFrame({"feature": np.arange(n_samples)})

    config = SimpleNamespace(
        project=SimpleNamespace(random_state=42),
        paths=SimpleNamespace(
            models_dir=tmp_path / "models",
            metrics_dir=tmp_path / "metrics",
            primary_data=tmp_path / "primary",
        ),
        schema_info=SimpleNamespace(
            target_col="loan_status",
            id_col="customer_id",
            numerical_features=[],
            categorical_features=[],
        ),
    )

    (tmp_path / "models").mkdir()
    (tmp_path / "metrics").mkdir()
    (tmp_path / "models" / "logistic_regression_baseline.joblib").write_bytes(b"fake")

    oof_raw = np.where(y.to_numpy() == 1, 0.75, 0.25).astype(float)
    oof_raw[::9] = np.clip(oof_raw[::9] + 0.1, 0.0, 1.0)

    class DummyModel:
        def get_params(self, deep: bool = True) -> dict[str, Any]:
            return {}

        def set_params(self, **params: Any) -> DummyModel:
            return self

    monkeypatch.setattr(calibrate_model, "load_config", lambda: config)
    monkeypatch.setattr(calibrate_model.joblib, "load", lambda path: DummyModel())
    monkeypatch.setattr(calibrate_model, "clone", lambda model: model)
    monkeypatch.setattr(
        calibrate_model,
        "load_training_raw_features",
        lambda loaded_config: (X.copy(), y.copy()),
    )
    monkeypatch.setattr(
        calibrate_model,
        "generate_oof_probabilities",
        lambda *args, **kwargs: oof_raw.copy(),
    )

    calibrate_model.main()

    assert (tmp_path / "models" / "probability_calibrator.joblib").is_file()
    assert (tmp_path / "metrics" / "threshold_comparison.csv").is_file()
    assert (tmp_path / "metrics" / "selected_threshold.json").is_file()
    assert (tmp_path / "metrics" / "calibration_training.json").is_file()

    threshold_report = json.loads(
        (tmp_path / "metrics" / "selected_threshold.json").read_text(encoding="utf-8")
    )
    selected = round(float(threshold_report["selected_threshold"]), 2)
    evaluated = [round(value, 2) for value in threshold_report["thresholds_evaluated"]]

    assert threshold_report["dataset"] == "training_oof_calibrated"
    assert selected in evaluated
    assert 0.10 <= selected <= 0.90


def test_generate_oof_probabilities_is_aligned_and_uses_no_test_data() -> None:
    """Small real OOF smoke test with synthetic in-memory training data."""

    from src.data.config_loader import load_config
    from src.features.build_features import FeaturePipelineBuilder

    config = load_config()
    builder = FeaturePipelineBuilder(config)

    n_samples = 40
    rng = np.random.default_rng(42)
    y = pd.Series([0, 1] * (n_samples // 2))
    X = pd.DataFrame(
        {
            "person_age": rng.integers(18, 60, n_samples),
            "person_income": rng.integers(20_000, 100_000, n_samples),
            "person_emp_length": rng.integers(0, 10, n_samples),
            "loan_amnt": rng.integers(1_000, 20_000, n_samples),
            "loan_int_rate": rng.uniform(5, 25, n_samples),
            "loan_percent_income": rng.uniform(0.05, 0.4, n_samples),
            "cb_person_cred_hist_length": rng.integers(0, 10, n_samples),
            "person_home_ownership": rng.choice(["RENT", "OWN"], n_samples),
            "loan_intent": rng.choice(["PERSONAL", "EDUCATION"], n_samples),
            "loan_grade": rng.choice(["A", "B", "C"], n_samples),
            "cb_person_default_on_file": rng.choice(["Y", "N"], n_samples),
        }
    )

    numerical = [
        *config.schema_info.numerical_features,
        "loan_to_income_ratio",
        "loan_per_emp_year",
        "risk_burden_index",
    ]
    categorical = list(config.schema_info.categorical_features)

    oof = generate_oof_probabilities(
        LogisticRegression(max_iter=200),
        X,
        y,
        builder,
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=42),
        numerical_columns=numerical,
        categorical_columns=categorical,
    )

    assert oof.shape == (n_samples,)
    assert np.isfinite(oof).all()
    assert ((0.0 <= oof) & (oof <= 1.0)).all()
