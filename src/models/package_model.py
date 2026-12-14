"""Package trained model, preprocessor, calibrator, and threshold for inference.

The packaging step is the only place where the individually trained artifacts
are combined into a single, production-oriented bundle.  It never fits a model
and never reads the final test split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from src.data.config_loader import load_config
from src.evaluation.thresholds import load_selected_threshold


ADDED_NUMERICAL_FEATURES: list[str] = [
    "loan_to_income_ratio",
    "loan_per_emp_year",
    "risk_burden_index",
]


def _load_optional_calibrator(models_dir: Path) -> tuple[Any | None, dict[str, Any]]:
    """Load the calibrated-probability artifact when training produced one."""

    calibrator_path = models_dir / "probability_calibrator.joblib"

    # ``is_file`` is intentional: it checks the real filesystem and therefore
    # keeps packaging deterministic when optional calibration is not enabled.
    if not calibrator_path.is_file():
        return None, {
            "method": "none",
            "fitted": False,
            "probability_is_calibrated": False,
        }

    calibrator = joblib.load(calibrator_path)

    if not hasattr(calibrator, "transform"):
        raise ValueError(
            "Calibrator artifact does not support transform(): "
            f"{calibrator_path}"
        )

    metadata = (
        calibrator.metadata()
        if hasattr(calibrator, "metadata")
        else {"method": type(calibrator).__name__, "fitted": True}
    )
    metadata = {**metadata, "probability_is_calibrated": True}

    return calibrator, metadata


def main() -> None:
    """Validate and package the selected model and preprocessing artifacts."""

    config = load_config()

    models_dir = Path(config.paths.models_dir)
    metrics_dir = Path(config.paths.metrics_dir)

    model_path = models_dir / "logistic_regression_baseline.joblib"
    preprocessor_path = models_dir / "preprocessor.joblib"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    if not preprocessor_path.exists():
        raise FileNotFoundError(
            f"Fitted preprocessor not found: {preprocessor_path}"
        )

    print("Loading trained artifacts...")

    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    calibrator, calibration_metadata = _load_optional_calibrator(models_dir)
    decision_threshold, threshold_metadata = load_selected_threshold(metrics_dir)

    # Collect feature schema.
    numerical_features = list(
        config.schema_info.numerical_features
    )

    categorical_features = list(
        config.schema_info.categorical_features
    )

    raw_features = (
        numerical_features + categorical_features
    )

    engineered_features = (
        numerical_features + ADDED_NUMERICAL_FEATURES
        + categorical_features
    )

    # Validate preprocessing output dimensions.
    preprocessor_feature_count = len(
        preprocessor.get_feature_names_out()
    )

    model_feature_count = model.n_features_in_

    if preprocessor_feature_count != model_feature_count:
        raise ValueError(
            "Feature dimension mismatch: "
            f"Preprocessor produces {preprocessor_feature_count} "
            f"features, but model expects {model_feature_count}."
        )

    # Validate the actual columns selected by ColumnTransformer.
    if not hasattr(preprocessor, "transformers_"):
        raise ValueError(
            "Preprocessor has not been fitted."
        )

    fitted_transformers = {
        name: list(columns)
        for name, _, columns in preprocessor.transformers_
        if name in {"num", "cat"}
    }

    fitted_numerical_features = fitted_transformers.get("num", [])
    fitted_categorical_features = fitted_transformers.get("cat", [])

    if fitted_numerical_features != engineered_features[:len(fitted_numerical_features)]:
        raise ValueError(
            "Numerical feature schema mismatch."
        )

    if fitted_categorical_features != categorical_features:
        raise ValueError(
            "Categorical feature schema mismatch."
        )

    if len(fitted_numerical_features) + len(fitted_categorical_features) != len(engineered_features):
        raise ValueError(
            "Unexpected number of input features."
        )

    # Build the production artifact.
    artifact: dict[str, Any] = {
        "model": model,
        "preprocessor": preprocessor,
        "calibrator": calibrator,
        "decision_threshold": decision_threshold,
        "raw_features": raw_features,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "added_numerical_features": ADDED_NUMERICAL_FEATURES,
        "model_feature_count": model_feature_count,
        "preprocessor_feature_count": preprocessor_feature_count,
        "project_version": config.project.version,
        "calibration_metadata": calibration_metadata,
        "threshold_metadata": threshold_metadata,
        "feature_metadata": {
            "raw_feature_count": len(raw_features),
            "engineered_feature_count": len(engineered_features),
            "model_feature_count": model_feature_count,
            "numerical_features": numerical_features,
            "categorical_features": categorical_features,
            "added_numerical_features": ADDED_NUMERICAL_FEATURES,
        },
        "model_metadata": {
            "model_type": type(model).__name__,
            "project_version": config.project.version,
            "probability_calibrated": calibrator is not None,
            "decision_threshold": decision_threshold,
            "random_state": config.project.random_state,
        },
    }

    output_path = models_dir / "credit_risk_model_bundle.joblib"

    joblib.dump(artifact, output_path)

    print("\n" + "=" * 60)
    print("MODEL PACKAGING COMPLETED")
    print("=" * 60)

    print(f"Raw input features: {len(raw_features)}")
    print(f"Engineered input features: {len(engineered_features)}")
    print(f"Model features: {model_feature_count}")
    print(
        "Probability calibration: "
        f"{calibration_metadata.get('method', 'none')} "
        f"(applied={calibrator is not None})"
    )
    print(f"Decision threshold: {decision_threshold}")
    print(f"Threshold source: {threshold_metadata.get('source')}")
    print(f"Artifact saved to: {output_path}")


if __name__ == "__main__":
    main()
