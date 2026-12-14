"""
Credit Risk Prediction Module.

This module provides a production-oriented inference interface
for the Credit Risk Scoring model.
"""

import math
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.config_loader import load_config
from src.features.build_features import FeaturePipelineBuilder
from src.validation_contract import (
    INTEGER_NUMERICAL_FEATURES,
    NUMERICAL_FEATURE_RANGES,
)


class CreditRiskPredictor:
    """
    Predict customer credit default risk using a trained model.

    The inference pipeline consists of:

    1. Input validation
    2. DataFrame construction
    3. Domain feature engineering
    4. Preprocessing
    5. Feature schema validation
    6. Probability prediction
    7. Risk classification
    """

    def __init__(
        self,
        bundle_path: str | Path = "models/credit_risk_model_bundle.joblib",
    ) -> None:
        """
        Initialize the prediction engine.

        Args:
            bundle_path:
                Path to the serialized model bundle.

        Raises:
            FileNotFoundError:
                If the model bundle does not exist.

            KeyError:
                If required artifacts are missing.
        """

        self.bundle_path = Path(bundle_path)

        # ------------------------------------------
        # 1. Check model bundle
        # ------------------------------------------

        if not self.bundle_path.is_file():
            raise FileNotFoundError(
                f"Model bundle not found: "
                f"{self.bundle_path.resolve()}"
            )

        # ------------------------------------------
        # 2. Load model artifacts
        # ------------------------------------------

        self.artifact: dict[str, Any] = joblib.load(
            self.bundle_path
        )

        required_keys = {
        "model",
        "preprocessor",
        "decision_threshold",
        "raw_features",
        "numerical_features",
        "categorical_features",
        "added_numerical_features",
        }

        missing_keys = required_keys.difference(
            self.artifact.keys()
        )

        if missing_keys:
            raise KeyError(
                "Model bundle is missing required keys: "
                f"{sorted(missing_keys)}"
            )

        self.model = self.artifact["model"]

        self.preprocessor = self.artifact["preprocessor"]

        self.threshold = float(
            self.artifact["decision_threshold"]
        )

        # Optional probability calibrator.  Bundles created before calibration
        # was introduced simply do not contain this key and remain valid.
        self.calibrator = self.artifact.get("calibrator")
        self.calibration_metadata: dict[str, Any] = dict(
            self.artifact.get("calibration_metadata", {})
        )
        self.threshold_metadata: dict[str, Any] = dict(
            self.artifact.get("threshold_metadata", {})
        )

        # ------------------------------------------
        # 3. Load project configuration
        # ------------------------------------------

        self.config = load_config()

        self.builder = FeaturePipelineBuilder(
            self.config
        )

        # ------------------------------------------
        # 4. Load feature schema
        # ------------------------------------------

        self.numerical_features: list[str] = list(
            self.artifact["numerical_features"]
        )

        self.categorical_features: list[str] = list(
            self.artifact["categorical_features"]
        )

        self.added_numerical_features: list[str] = list(
            self.artifact["added_numerical_features"]
        )

        self.raw_features: list[str] = list(
            self.artifact["raw_features"]
        )

        self.processed_numerical_features: list[str] = (
            self.numerical_features
            + self.added_numerical_features
        )

        # ------------------------------------------
        # 5. Basic artifact validation
        # ------------------------------------------

        if not 0.0 < self.threshold < 1.0:
            raise ValueError(
                f"Invalid decision threshold: {self.threshold}"
            )

        if not hasattr(self.model, "predict_proba"):
            raise TypeError(
                "The loaded model does not support predict_proba()."
            )

        if not hasattr(self.model, "feature_names_in_"):
            raise ValueError(
                "The loaded model does not contain feature names. "
                "Expected a model fitted with a pandas DataFrame."
            )

        if not hasattr(self.preprocessor, "transform"):
            raise TypeError(
                "The loaded preprocessor does not support transform()."
            )

        if self.calibrator is not None:
            if not hasattr(self.calibrator, "transform"):
                raise TypeError(
                    "The loaded calibrator does not support transform()."
                )
            if not getattr(self.calibrator, "is_fitted", True):
                raise ValueError(
                    "The loaded calibrator has not been fitted."
                )

        self.expected_feature_names: list[str] = (
            self.model.feature_names_in_.tolist()
        )

        self.expected_feature_count: int = (
            int(self.model.n_features_in_)
        )

        print("CreditRiskPredictor initialized successfully.")
        print(f"Expected model features: {self.expected_feature_count}")
        print(
            "Probability calibration: "
            f"{'enabled' if self.calibrator is not None else 'disabled'}"
        )
        print(f"Decision threshold: {self.threshold}")

    # ==================================================
    # INPUT VALIDATION
    # ==================================================

    def validate_input(
        self,
        customer_data: dict[str, Any],
    ) -> None:
        """
        Validate raw customer input.

        Args:
            customer_data:
                Dictionary containing raw customer features.

        Returns:
            None

        Raises:
            TypeError:
                If input or an individual field has an unsupported type.

            ValueError:
                If required/unexpected features exist, values are missing,
                numeric values are non-finite/out of range, integer-semantic
                fields are fractional, or categorical values are unsupported.
        """

        if not isinstance(customer_data, dict):
            raise TypeError(
                "customer_data must be a dictionary."
            )

        received_features = set(customer_data.keys())

        expected_features = set(self.raw_features)

        missing_features = (
            expected_features - received_features
        )

        unexpected_features = (
            received_features - expected_features
        )

        if missing_features:
            raise ValueError(
                "Missing required features: "
                f"{sorted(missing_features)}"
            )

        if unexpected_features:
            raise ValueError(
                "Unexpected features received: "
                f"{sorted(unexpected_features, key=str)}"
            )

        # Check for invalid missing values.
        missing_values = [
            feature
            for feature, value in customer_data.items()
            if value is None
        ]

        if missing_values:
            raise ValueError(
                "None values are not allowed for features: "
                f"{sorted(missing_values, key=str)}"
            )

        for feature in self.numerical_features:
            minimum, maximum = NUMERICAL_FEATURE_RANGES[feature]
            self._validate_numeric_feature(
                feature=feature,
                value=customer_data[feature],
                minimum=minimum,
                maximum=maximum,
                integer=feature in INTEGER_NUMERICAL_FEATURES,
            )

        for feature in self.categorical_features:
            self._validate_categorical_feature(
                feature=feature,
                value=customer_data[feature],
            )

    @staticmethod
    def _validate_numeric_feature(
        *,
        feature: str,
        value: Any,
        minimum: float,
        maximum: float,
        integer: bool = False,
    ) -> None:
        """Validate one numerical field without coercing invalid inputs."""

        if value is None:
            raise ValueError(
                f"{feature}: a numeric value is required; received None."
            )

        if isinstance(value, (bool, np.bool_)):
            raise TypeError(
                f"{feature}: boolean values are not valid numbers; "
                f"received {type(value).__name__}."
            )

        if not isinstance(value, Real):
            raise TypeError(
                f"{feature}: expected a finite numeric value; "
                f"received {type(value).__name__}."
            )

        try:
            numeric_value = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                f"{feature}: value cannot be represented as a finite number."
            ) from exc

        if not math.isfinite(numeric_value):
            if math.isnan(numeric_value):
                raise ValueError(
                    f"{feature}: NaN is not allowed."
                )
            raise ValueError(
                f"{feature}: positive or negative infinity is not allowed."
            )

        if integer and not isinstance(value, Integral):
            raise TypeError(
                f"{feature}: integer-semantic field requires an integer; "
                f"received {type(value).__name__}"
                + (
                    " with a fractional value."
                    if numeric_value % 1 != 0
                    else "."
                )
            )

        if numeric_value < minimum or numeric_value > maximum:
            raise ValueError(
                f"{feature}: value out of range; "
                f"must be between {minimum:g} and {maximum:g} inclusive."
            )

    def _validate_categorical_feature(
        self,
        *,
        feature: str,
        value: Any,
    ) -> None:
        """Validate one categorical field against fitted encoder categories."""

        if value is None:
            raise ValueError(
                f"{feature}: a categorical value is required; received None."
            )

        if not isinstance(value, str):
            raise TypeError(
                f"{feature}: expected a supported category string; "
                f"received {type(value).__name__}."
            )

        if value == "":
            raise ValueError(
                f"{feature}: empty strings are not allowed."
            )

        supported_values = self._get_supported_categorical_values(feature)

        if value not in supported_values:
            supported_display = ", ".join(
                sorted(str(category) for category in supported_values)
            )
            raise ValueError(
                f"{feature}: unsupported category; "
                f"supported categories: {supported_display}."
            )

    def _get_supported_categorical_values(self, feature: str) -> list[str]:
        """Return categories learned by the fitted categorical encoder."""

        categorical_pipeline = (
            self.preprocessor.named_transformers_["cat"]
        )

        categorical_encoder = (
            categorical_pipeline.named_steps["onehot"]
        )

        feature_index = self.categorical_features.index(feature)

        return list(
            categorical_encoder.categories_[feature_index]
        )

    # ==================================================
    # FEATURE SCHEMA VALIDATION
    # ==================================================

    def _get_processed_feature_names(self) -> list[str]:
        """
        Reconstruct transformed feature names.

        Returns:
            list[str]:
                Ordered feature names matching training schema.
        """

        categorical_pipeline = (
            self.preprocessor.named_transformers_["cat"]
        )

        categorical_encoder = (
            categorical_pipeline.named_steps["onehot"]
        )

        encoded_categorical_features = (
            categorical_encoder
            .get_feature_names_out(
                self.categorical_features
            )
            .tolist()
        )

        processed_feature_names = (
            self.processed_numerical_features
            + encoded_categorical_features
        )

        return processed_feature_names

    def _validate_feature_schema(
        self,
        processed_data: Any,
        processed_feature_names: list[str],
    ) -> None:
        """
        Validate transformed feature names and dimensions.

        Args:
            processed_data:
                Transformed numerical matrix.

            processed_feature_names:
                Ordered names of transformed features.

        Returns:
            None

        Raises:
            ValueError:
                If feature names or dimensions mismatch.
        """

        if processed_feature_names != self.expected_feature_names:
            raise ValueError(
                "Inference feature schema does not match "
                "the training feature schema.\n"
                f"Expected: {self.expected_feature_names}\n"
                f"Received: {processed_feature_names}"
            )

        if processed_data.shape[1] != self.expected_feature_count:
            raise ValueError(
                "Feature dimension mismatch.\n"
                f"Expected: {self.expected_feature_count}\n"
                f"Received: {processed_data.shape[1]}"
            )

    # ==================================================
    # PREDICTION
    # ==================================================

    def predict(
        self,
        customer_data: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Generate credit default risk prediction.

        Args:
            customer_data:
                Raw customer features.

        Returns:
            dict[str, Any]:
                Prediction result containing:

                - default_probability
                - risk_level
                - decision_threshold

        Raises:
            ValueError:
                If input validation or feature schema fails.
        """

        # ------------------------------------------
        # 1. Validate customer input
        # ------------------------------------------

        self.validate_input(customer_data)

        # ------------------------------------------
        # 2. Create input DataFrame
        # ------------------------------------------

        customer_df = pd.DataFrame(
            [customer_data],
            columns=self.raw_features,
        )

        # ------------------------------------------
        # 3. Domain Feature Engineering
        # ------------------------------------------

        engineered_df = (
            self.builder.engineer_domain_features(
                customer_df
            )
        )

        # ------------------------------------------
        # 4. Apply fitted preprocessing pipeline
        # ------------------------------------------

        processed_data = self.preprocessor.transform(
            engineered_df
        )

        # ------------------------------------------
        # 5. Reconstruct processed feature names
        # ------------------------------------------

        processed_feature_names = (
            self._get_processed_feature_names()
        )

        # ------------------------------------------
        # 6. Validate feature schema
        # ------------------------------------------

        self._validate_feature_schema(
            processed_data,
            processed_feature_names,
        )

        # ------------------------------------------
        # 7. Build DataFrame with correct names
        # ------------------------------------------

        processed_df = pd.DataFrame(
            processed_data,
            columns=processed_feature_names,
            index=engineered_df.index,
        )

        # ------------------------------------------
        # 8. Predict default probability
        # ------------------------------------------

        raw_probability = float(
            self.model.predict_proba(
                processed_df
            )[0, 1]
        )

        if not math.isfinite(raw_probability):
            raise ValueError(
                "The model produced a non-finite default probability."
            )

        if not 0.0 <= raw_probability <= 1.0:
            raise ValueError(
                "The model produced a probability outside [0, 1]."
            )

        # ------------------------------------------
        # 9. Apply fitted probability calibration
        # ------------------------------------------

        if self.calibrator is not None:
            default_probability = float(
                self.calibrator.transform(
                    np.asarray([raw_probability], dtype=float)
                )[0]
            )
        else:
            default_probability = raw_probability

        if not math.isfinite(default_probability):
            raise ValueError(
                "The calibrator produced a non-finite probability."
            )

        default_probability = min(
            max(default_probability, 0.0),
            1.0,
        )

        # ------------------------------------------
        # 10. Classify customer risk
        # ------------------------------------------

        is_high_risk = (
            default_probability >= self.threshold
        )

        risk_level = (
            "HIGH_RISK"
            if is_high_risk
            else "LOW_RISK"
        )

        # ------------------------------------------
        # 11. Return prediction result
        # ------------------------------------------

        return {
            "default_probability": default_probability,
            "risk_level": risk_level,
            "decision_threshold": self.threshold,
        }