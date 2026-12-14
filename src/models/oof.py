"""Leakage-safe out-of-fold probability generation.

The helper in this module refits preprocessing inside every cross-validation
training fold and only transforms the held-out validation fold.  It never reads
the final test split.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.data.config_loader import AppConfig
from src.features.build_features import FeaturePipelineBuilder

ADDED_NUMERICAL_FEATURES: list[str] = [
    "loan_to_income_ratio",
    "loan_per_emp_year",
    "risk_burden_index",
]


def get_feature_columns(config: AppConfig) -> tuple[list[str], list[str]]:
    """Return the numerical and categorical columns used by preprocessing."""

    numerical_columns = [
        *config.schema_info.numerical_features,
        *ADDED_NUMERICAL_FEATURES,
    ]
    categorical_columns = list(config.schema_info.categorical_features)
    return numerical_columns, categorical_columns


def load_training_raw_features(
    config: AppConfig,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the training split only and separate raw features from the target."""

    from pathlib import Path

    train_path = Path(config.paths.primary_data) / "train.parquet"

    if not train_path.is_file():
        raise FileNotFoundError(f"Training data not found: {train_path}")

    train_df = pd.read_parquet(train_path)

    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    if target_col not in train_df.columns:
        raise ValueError(f"Training data is missing target column: {target_col}")

    y = train_df[target_col].astype(int).reset_index(drop=True)
    if y.nunique() < 2:
        raise ValueError("Training target must contain both classes.")

    drop_columns = [target_col, id_col]
    X_raw = (
        train_df.drop(columns=drop_columns)
        .reset_index(drop=True)
    )

    return X_raw, y


def generate_oof_probabilities(
    model: Any,
    X_raw: pd.DataFrame,
    y: pd.Series,
    builder: FeaturePipelineBuilder,
    *,
    cv: StratifiedKFold,
    numerical_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> np.ndarray:
    """Generate out-of-fold positive-class probabilities.

    Args:
        model: Unfitted (or clonable) classifier with ``predict_proba``.
        X_raw: Raw training features only (target and ID removed).
        y: Binary target aligned with ``X_raw``.
        builder: Feature pipeline builder used for domain features.
        cv: Deterministic stratified cross-validation splitter.
        numerical_columns: Optional explicit numerical schema.
        categorical_columns: Optional explicit categorical schema.

    Returns:
        A NumPy array of out-of-fold default probabilities aligned with ``y``.
    """

    if len(X_raw) != len(y):
        raise ValueError("X_raw and y must have the same number of rows.")

    y_reset = y.astype(int).reset_index(drop=True)
    X_reset = X_raw.reset_index(drop=True)

    if y_reset.nunique() < 2:
        raise ValueError("Both classes are required for out-of-fold predictions.")

    X_engineered = builder.engineer_domain_features(X_reset)

    if numerical_columns is None or categorical_columns is None:
        raise ValueError(
            "numerical_columns and categorical_columns are required."
        )

    missing = {
        *numerical_columns,
        *categorical_columns,
    } - set(X_engineered.columns)
    if missing:
        raise ValueError(
            "Feature engineering did not produce required columns: "
            f"{sorted(missing)}"
        )

    oof = np.full(len(y_reset), np.nan, dtype=float)

    for fold_index, (train_idx, validation_idx) in enumerate(
        cv.split(X_engineered, y_reset),
        start=1,
    ):
        X_train = X_engineered.iloc[train_idx]
        X_validation = X_engineered.iloc[validation_idx]
        y_train = y_reset.iloc[train_idx]

        fold_preprocessor = builder.build_preprocessor(
            numerical_columns,
            categorical_columns,
        )
        X_train_processed = fold_preprocessor.fit_transform(X_train)
        X_validation_processed = fold_preprocessor.transform(X_validation)

        fold_model = clone(model)
        fold_model.fit(X_train_processed, y_train)

        oof[validation_idx] = fold_model.predict_proba(
            X_validation_processed
        )[:, 1]

        if not np.isfinite(oof[validation_idx]).all():
            raise ValueError(
                f"Fold {fold_index} produced non-finite probabilities."
            )

    if not np.isfinite(oof).all():
        raise ValueError("Out-of-fold probabilities contain missing values.")

    return oof
