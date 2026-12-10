"""Package trained model and preprocessing artifacts for inference."""

from pathlib import Path
from typing import Any

import joblib

from src.data.config_loader import load_config


DECISION_THRESHOLD: float = 0.40

ADDED_NUMERICAL_FEATURES: list[str] = [
    "loan_to_income_ratio",
    "loan_per_emp_year",
    "risk_burden_index",
]


def main() -> None:
    """Validate and package the selected model and preprocessor."""

    config = load_config()

    models_dir = Path(config.paths.models_dir)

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
        "decision_threshold": DECISION_THRESHOLD,
        "raw_features": raw_features,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "added_numerical_features": ADDED_NUMERICAL_FEATURES,
        "model_feature_count": model_feature_count,
        "preprocessor_feature_count": preprocessor_feature_count,
        "project_version": config.project.version,
    }

    output_path = models_dir / "credit_risk_model_bundle.joblib"

    joblib.dump(artifact, output_path)

    print("\n" + "=" * 60)
    print("MODEL PACKAGING COMPLETED")
    print("=" * 60)

    print(f"Raw input features: {len(raw_features)}")
    print(f"Engineered input features: {len(engineered_features)}")
    print(f"Model features: {model_feature_count}")
    print(f"Decision threshold: {DECISION_THRESHOLD}")
    print(f"Artifact saved to: {output_path}")


if __name__ == "__main__":
    main()