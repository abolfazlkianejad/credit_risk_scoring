"""OOF coverage, fold separation, orientation, and reproducibility tests."""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.api.schemas import SAMPLE_CUSTOMER
from src.data.config_loader import load_config
from src.models.oof import generate_oof_probabilities, get_feature_columns


class SpyPreprocessor:
    """Record which rows are fitted and transformed, returning one feature."""

    instances: ClassVar[list[SpyPreprocessor]] = []

    def __init__(self) -> None:
        self.fit_values: list[list[float]] = []
        self.transform_values: list[list[float]] = []
        SpyPreprocessor.instances.append(self)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        values = X["person_income"].astype(float).tolist()
        self.fit_values.append(values)
        return np.asarray(values, dtype=float).reshape(-1, 1)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        values = X["person_income"].astype(float).tolist()
        self.transform_values.append(values)
        return np.asarray(values, dtype=float).reshape(-1, 1)


def _training_frame(n_samples: int = 40) -> tuple[pd.DataFrame, pd.Series]:
    incomes = np.array([10_000 + index * 1_000 for index in range(n_samples)], dtype=float)

    records: list[dict[str, Any]] = []
    for income in incomes:
        records.append({**dict(SAMPLE_CUSTOMER), "person_income": income})

    X = pd.DataFrame(records)
    # Learnable, deterministic target: positive class is higher income.
    y = pd.Series((incomes > np.median(incomes)).astype(int))

    return X, y


@pytest.fixture
def spy_builder(monkeypatch: pytest.MonkeyPatch) -> type[SpyPreprocessor]:
    SpyPreprocessor.instances = []
    monkeypatch.setattr(
        "src.features.build_features.FeaturePipelineBuilder.build_preprocessor",
        lambda self, num_cols, cat_cols: SpyPreprocessor(),
    )
    return SpyPreprocessor


def _run_oof(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> np.ndarray:
    config = load_config()
    numerical, categorical = get_feature_columns(config)

    return generate_oof_probabilities(
        LogisticRegression(max_iter=500),
        X,
        y,
        __import__(
            "src.features.build_features",
            fromlist=["FeaturePipelineBuilder"],
        ).FeaturePipelineBuilder(config),
        cv=StratifiedKFold(n_splits=4, shuffle=True, random_state=random_state),
        numerical_columns=numerical,
        categorical_columns=categorical,
    )


def test_oof_has_exactly_one_prediction_per_training_row(
    spy_builder: type[SpyPreprocessor],
) -> None:
    X, y = _training_frame()
    incomes = sorted(X["person_income"].tolist())

    oof = _run_oof(X, y)

    assert oof.shape == (len(X),)
    assert np.isfinite(oof).all()
    assert ((0.0 <= oof) & (oof <= 1.0)).all()

    transformed_rows = sorted(
        value
        for preprocessor in spy_builder.instances
        for value in preprocessor.transform_values[0]
    )
    assert transformed_rows == incomes
    assert len(transformed_rows) == len(set(transformed_rows)) == len(X)


def test_each_fold_fits_on_training_rows_and_transforms_disjoint_validation_rows(
    spy_builder: type[SpyPreprocessor],
) -> None:
    X, y = _training_frame()

    _run_oof(X, y)

    assert len(spy_builder.instances) == 4

    for preprocessor in spy_builder.instances:
        assert len(preprocessor.fit_values) == 1
        assert len(preprocessor.transform_values) == 1

        fitted = set(preprocessor.fit_values[0])
        validated = set(preprocessor.transform_values[0])

        assert fitted.isdisjoint(validated)
        assert len(fitted) == 30
        assert len(validated) == 10
        assert fitted | validated == set(X["person_income"].tolist())


def test_oof_uses_positive_class_column_not_inverted_probability(
    spy_builder: type[SpyPreprocessor],
) -> None:
    X, y = _training_frame()

    oof = _run_oof(X, y)

    # Income drives the target; correct orientation must beat chance.
    assert roc_auc_score(y, oof) > 0.5


def test_oof_is_reproducible_with_fixed_random_state(
    spy_builder: type[SpyPreprocessor],
) -> None:
    X, y = _training_frame()

    first = _run_oof(X, y, random_state=42)
    second = _run_oof(X, y, random_state=42)
    different = _run_oof(X, y, random_state=7)

    np.testing.assert_allclose(first, second)
    assert not np.allclose(first, different)


def test_feature_columns_have_stable_order() -> None:
    config = load_config()
    numerical, categorical = get_feature_columns(config)

    assert numerical == [
        *config.schema_info.numerical_features,
        "loan_to_income_ratio",
        "loan_per_emp_year",
        "risk_burden_index",
    ]
    assert categorical == list(config.schema_info.categorical_features)
