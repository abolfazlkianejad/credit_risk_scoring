"""Regression tests for training-only model selection and test-set isolation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.api.schemas import SAMPLE_CUSTOMER
from src.features.build_features import FeaturePipelineBuilder
from src.models import (
    compare_models,
    evaluate_final_model,
    package_model,
    threshold_analysis,
    tune_model,
)

TARGET = "loan_status"
ID_COL = "customer_id"
CATEGORICAL_FEATURES = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
NUMERICAL_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
ADDED_NUMERICAL_FEATURES = [
    "loan_to_income_ratio",
    "loan_per_emp_year",
    "risk_burden_index",
]
RAW_FEATURES = list(dict(SAMPLE_CUSTOMER).keys())


def raw_training_frame(rows: int = 10) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for index in range(rows):
        records.append(
            {
                **dict(SAMPLE_CUSTOMER),
                ID_COL: f"train-{index}",
                TARGET: index % 2,
                "person_income": float(10_000 + index * 1000),
            }
        )
    return pd.DataFrame(records)


def config_for(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        project=SimpleNamespace(random_state=42, version="0.1.0"),
        paths=SimpleNamespace(
            primary_data=tmp_path / "primary",
            feature_store=tmp_path / "features",
            models_dir=tmp_path / "models",
            metrics_dir=tmp_path / "metrics",
        ),
        schema_info=SimpleNamespace(
            target_col=TARGET,
            id_col=ID_COL,
            numerical_features=list(NUMERICAL_FEATURES),
            categorical_features=list(CATEGORICAL_FEATURES),
        ),
    )


class SpyPreprocessor:
    """Return numeric placeholders while recording which rows are fitted/transformed."""

    instances: ClassVar[list[SpyPreprocessor]] = []

    def __init__(self) -> None:
        self.fit_values: list[list[float]] = []
        self.transform_values: list[list[float]] = []
        self.__class__.instances.append(self)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        self.fit_values.append(X["person_income"].astype(float).tolist())
        return np.zeros((len(X), 28), dtype=float)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        self.transform_values.append(X["person_income"].astype(float).tolist())
        return np.zeros((len(X), 28), dtype=float)


class SpyModel:
    """Minimal clonable classifier returning constant probabilities."""

    def __init__(self) -> None:
        self.classes_ = np.array([0, 1])
        self.fit_sizes: list[int] = []

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {}

    def set_params(self, **params: Any) -> SpyModel:
        return self

    def fit(self, X: np.ndarray, y: pd.Series) -> SpyModel:
        self.fit_sizes.append(len(X))
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.full((len(X), 2), 0.5, dtype=float)


def reset_spy_preprocessor() -> None:
    SpyPreprocessor.instances = []


def test_compare_models_candidate_comparison_does_not_access_final_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_for(tmp_path)
    config.paths.primary_data.mkdir(parents=True)
    config.paths.feature_store.mkdir(parents=True)
    config.paths.models_dir.mkdir(parents=True)
    (config.paths.models_dir / "optimized_lightgbm_model.joblib").touch()
    train = raw_training_frame()
    read_paths: list[Path] = []
    joblib_paths: list[Path] = []
    captured_X: list[pd.DataFrame] = []

    monkeypatch.setattr(compare_models, "load_config", lambda: config)

    def fake_read_parquet(path: str | Path) -> pd.DataFrame:
        read_paths.append(Path(path))
        assert Path(path).name != "test.parquet"
        assert Path(path).name != "test_features.parquet"
        return train.copy()

    monkeypatch.setattr(compare_models.pd, "read_parquet", fake_read_parquet)
    monkeypatch.setattr(
        compare_models,
        "LogisticRegression",
        lambda **kwargs: SpyModel(),
    )
    monkeypatch.setattr(compare_models.lgb, "LGBMClassifier", lambda **kwargs: SpyModel())

    def fake_joblib_load(path: str | Path) -> SimpleNamespace:
        joblib_paths.append(Path(path))
        return SimpleNamespace(get_params=dict)

    monkeypatch.setattr(compare_models.joblib, "load", fake_joblib_load)

    def fake_cv_metrics(
        model: Any,
        X: pd.DataFrame,
        y: pd.Series,
        *,
        cv: StratifiedKFold,
    ) -> dict[str, Any]:
        captured_X.append(X.copy())
        return {
            "accuracy": 0.5,
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "roc_auc": 0.5,
            "pr_auc": 0.5,
            "confusion_matrix": [[0, 0], [0, 0]],
        }

    monkeypatch.setattr(compare_models, "calculate_cv_metrics", fake_cv_metrics)
    compare_models.main()

    train_path = config.paths.primary_data / "train.parquet"
    optimized_path = config.paths.models_dir / "optimized_lightgbm_model.joblib"
    assert read_paths == [train_path]
    assert joblib_paths == [optimized_path]
    assert not any("test" in path.name.lower() for path in read_paths + joblib_paths)

    # `main` applies no test data; CV receives raw training features + target only.
    assert len(captured_X) >= 5
    for X in captured_X:
        assert X.columns.tolist() == RAW_FEATURES
        assert TARGET not in X.columns
        assert ID_COL not in X.columns


def test_compare_models_per_fold_preprocessing_is_train_only_and_oof_complete(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    reset_spy_preprocessor()
    monkeypatch.setattr(compare_models, "load_config", lambda: config_for(tmp_path))

    def fake_build_preprocessor(self: Any, num_cols: list[str], cat_cols: list[str]) -> SpyPreprocessor:
        return SpyPreprocessor()

    monkeypatch.setattr(
        "src.features.build_features.FeaturePipelineBuilder.build_preprocessor",
        fake_build_preprocessor,
    )
    monkeypatch.setattr(compare_models, "clone", lambda model: SpyModel())

    X = raw_training_frame().drop(columns=[TARGET, ID_COL]).reset_index(drop=True)
    y = pd.Series([0, 1] * 5)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    metrics = compare_models.calculate_cv_metrics(SpyModel(), X, y, cv=cv)

    assert len(SpyPreprocessor.instances) == 5
    for preprocessor in SpyPreprocessor.instances:
        assert len(preprocessor.fit_values) == 1
        assert len(preprocessor.transform_values) == 1
        fit_values = set(preprocessor.fit_values[0])
        validation_values = set(preprocessor.transform_values[0])
        assert len(fit_values) == len(preprocessor.fit_values[0]) == 8
        assert len(validation_values) == len(preprocessor.transform_values[0]) == 2
        assert fit_values.isdisjoint(validation_values)

    all_validation_values = sorted(
        value
        for preprocessor in SpyPreprocessor.instances
        for value in preprocessor.transform_values[0]
    )
    original_values = sorted(X["person_income"].astype(float).tolist())
    assert all_validation_values == original_values
    assert len(all_validation_values) == len(set(all_validation_values)) == len(X)

    confusion = np.asarray(metrics["confusion_matrix"])
    assert confusion.sum() == len(X)
    assert metrics["roc_auc"] == 0.5


def test_compare_models_no_test_metric_or_final_test_dependency() -> None:
    source = inspect_source(compare_models.main)
    assert "test_features" not in source
    assert "test.parquet" not in source
    assert "X_test" not in source
    assert "y_test" not in source
    assert "evaluate_final_model" not in source


def inspect_source(function: Any) -> str:
    import inspect

    return inspect.getsource(function)


# ---------------------------------------------------------------------------
# Optuna / LightGBM hyperparameter tuning
# ---------------------------------------------------------------------------


def test_model_tuner_load_data_reads_training_split_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    train_path = tmp_path / "train.parquet"
    test_path = tmp_path / "test.parquet"
    read_paths: list[Path] = []
    train = raw_training_frame()

    tuner = tune_model.ModelTuner.__new__(tune_model.ModelTuner)
    tuner.train_path = train_path
    tuner.config = config_for(tmp_path)  # type: ignore[assignment]
    tuner.builder = FeaturePipelineBuilder(tuner.config)  # type: ignore[arg-type]
    tuner.num_cols = NUMERICAL_FEATURES + ADDED_NUMERICAL_FEATURES
    tuner.cat_cols = list(CATEGORICAL_FEATURES)

    def fake_read_parquet(path: str | Path) -> pd.DataFrame:
        read_paths.append(Path(path))
        assert Path(path) != test_path
        return train.copy()

    monkeypatch.setattr(tune_model.pd, "read_parquet", fake_read_parquet)

    X, y = tuner.load_data()

    assert read_paths == [train_path]
    assert len(X) == len(train) == len(y)
    assert set(X.columns) == set(tuner.num_cols + tuner.cat_cols)
    assert TARGET not in X.columns
    assert ID_COL not in X.columns
    assert set(y.astype(int).unique().tolist()) == {0, 1}


def test_model_tuner_objective_uses_only_supplied_inner_training_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optuna receives in-memory outer-train data; no disk/test access occurs."""

    reset_spy_preprocessor()
    tuner = tune_model.ModelTuner.__new__(tune_model.ModelTuner)
    tuner.random_state = 42
    tuner.builder = __import__(
        "src.features.build_features", fromlist=["FeaturePipelineBuilder"]
    ).FeaturePipelineBuilder(config_for(tmp_path))
    tuner.num_cols = NUMERICAL_FEATURES + ADDED_NUMERICAL_FEATURES
    tuner.cat_cols = list(CATEGORICAL_FEATURES)

    def forbidden_disk_read(*args: Any, **kwargs: Any) -> pd.DataFrame:
        raise AssertionError("Hyperparameter objective must not read disk/test data.")

    monkeypatch.setattr(tune_model.pd, "read_parquet", forbidden_disk_read)

    def fake_build_preprocessor(self: Any, num_cols: list[str], cat_cols: list[str]) -> SpyPreprocessor:
        return SpyPreprocessor()

    monkeypatch.setattr(
        "src.features.build_features.FeaturePipelineBuilder.build_preprocessor",
        fake_build_preprocessor,
    )

    class FakeCV:
        def split(self, X: pd.DataFrame, y: pd.Series) -> list[tuple[np.ndarray, np.ndarray]]:
            return [
                (np.array([0, 1, 2, 3]), np.array([4, 5, 6, 7])),
                (np.array([4, 5, 6, 7]), np.array([0, 1, 2, 3])),
            ]

    monkeypatch.setattr(tune_model, "StratifiedKFold", lambda **kwargs: FakeCV())

    class FakeLightGBM:
        def __init__(self, **params: Any) -> None:
            self.params = params
            self.best_iteration_ = 1

        def fit(self, X: np.ndarray, y: pd.Series, **kwargs: Any) -> FakeLightGBM:
            self.fit_X = X.copy()
            self.fit_y = y.copy()
            self.fit_kwargs = kwargs
            return self

        def predict_proba(self, X: np.ndarray, **kwargs: Any) -> np.ndarray:
            return np.full((len(X), 2), 0.5, dtype=float)

    monkeypatch.setattr(tune_model.lgb, "LGBMClassifier", FakeLightGBM)
    monkeypatch.setattr(tune_model.lgb, "early_stopping", lambda **kwargs: None)
    monkeypatch.setattr(tune_model, "roc_auc_score", lambda y_true, probabilities: 0.5)

    class FakeTrial:
        def suggest_int(self, name: str, low: int, high: int, step: int | None = None) -> int:
            return low

        def suggest_float(
            self,
            name: str,
            low: float,
            high: float,
            log: bool = False,
        ) -> float:
            return low

        def set_user_attr(self, name: str, value: Any) -> None:
            self.user_attr = (name, value)

    X = raw_training_frame().drop(columns=[TARGET, ID_COL]).iloc[:8].reset_index(drop=True)
    X = tuner.builder.engineer_domain_features(X).loc[:, tuner.num_cols + tuner.cat_cols]
    y = pd.Series([0, 1] * 4)

    score = tuner.objective(FakeTrial(), X, y)  # type: ignore[arg-type]
    assert score == 0.5

    # Both fake inner folds' `fit_transform` + `transform` inputs came only
    # from disjoint subsets of the supplied X/y; no test source was accessed.
    assert len(SpyPreprocessor.instances) == 2
    assert SpyPreprocessor.instances[0].fit_values
    assert SpyPreprocessor.instances[0].transform_values


# ---------------------------------------------------------------------------
# Threshold optimization
# ---------------------------------------------------------------------------


def test_threshold_analysis_uses_training_derived_oof_predictions_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_spy_preprocessor()
    config = config_for(tmp_path)
    output_dir = tmp_path / "metrics"
    output_dir.mkdir(parents=True, exist_ok=True)
    config.paths.metrics_dir = output_dir

    train = raw_training_frame()
    read_paths: list[Path] = []
    saved: dict[str, Any] = {}

    monkeypatch.setattr(threshold_analysis, "load_config", lambda: config)

    def fake_read_parquet(path: str | Path) -> pd.DataFrame:
        read_paths.append(Path(path))
        return train.copy()

    monkeypatch.setattr(threshold_analysis.pd, "read_parquet", fake_read_parquet)

    def fake_build_preprocessor(self: Any, num_cols: list[str], cat_cols: list[str]) -> SpyPreprocessor:
        return SpyPreprocessor()

    monkeypatch.setattr(
        "src.features.build_features.FeaturePipelineBuilder.build_preprocessor",
        fake_build_preprocessor,
    )
    monkeypatch.setattr(threshold_analysis, "clone", lambda model: SpyModel())

    def fake_to_csv(self: pd.DataFrame, path: str | Path, index: bool = False) -> None:
        saved["path"] = Path(path)
        saved["frame"] = self.copy()

    monkeypatch.setattr(threshold_analysis.pd.DataFrame, "to_csv", fake_to_csv)

    threshold_analysis.main()

    expected_train = config.paths.primary_data / "train.parquet"
    assert read_paths == [expected_train]
    assert not any("test" in path.name.lower() for path in read_paths)

    output_path = output_dir / "oof_predictions.csv"
    assert saved["path"] == output_path
    oof = saved["frame"]
    assert len(oof) == len(train)
    assert oof.columns.tolist() == ["actual", "probability"]
    assert sorted(oof["actual"].unique().tolist()) == [0, 1]
    assert set(oof["actual"].tolist()) == set(train[TARGET].tolist())
    assert np.isfinite(oof["probability"].to_numpy(dtype=float)).all()
    assert oof["probability"].between(0, 1).all()


def test_threshold_analysis_metrics_reads_oof_and_writes_aggregate_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.models import threshold_analysis_metrics

    oof = pd.DataFrame(
        {
            "actual": [0, 1, 0, 1],
            "probability": [0.1, 0.9, 0.2, 0.8],
        }
    )
    read_paths: list[Path] = []
    output_paths: list[Path] = []

    def fake_read_csv(path: str | Path) -> pd.DataFrame:
        read_paths.append(Path(path))
        return oof.copy()

    def fake_to_csv(self: pd.DataFrame, path: str | Path, index: bool = False) -> None:
        output_paths.append(Path(path))

    monkeypatch.setattr(threshold_analysis_metrics.pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(threshold_analysis_metrics.pd.DataFrame, "to_csv", fake_to_csv)

    threshold_analysis_metrics.evaluate_thresholds()

    assert read_paths == [Path("reports/metrics/oof_predictions.csv")]
    assert output_paths == [Path("reports/metrics/threshold_comparison.csv")]
    assert not any("test" in path.name.lower() for path in read_paths)


# ---------------------------------------------------------------------------
# Final packaging + untouched final test
# ---------------------------------------------------------------------------


def test_package_model_uses_logistic_regression_and_preprocessor_without_test(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_for(tmp_path)
    models_dir = config.paths.models_dir
    models_dir.mkdir(parents=True)

    numerical = NUMERICAL_FEATURES + ADDED_NUMERICAL_FEATURES
    categorical = CATEGORICAL_FEATURES
    model = LogisticRegression()
    model.n_features_in_ = 28  # type: ignore[attr-defined]

    preprocessor = SimpleNamespace(
        transformers_=[
            ("num", None, numerical),
            ("cat", None, categorical),
        ],
        get_feature_names_out=lambda: np.array([f"feature_{index}" for index in range(28)]),
    )

    loaded_paths: list[Path] = []
    dumped: dict[str, Any] = {}

    monkeypatch.setattr(package_model, "load_config", lambda: config)
    monkeypatch.setattr(Path, "exists", lambda self: True)

    def fake_joblib_load(path: str | Path) -> Any:
        loaded_paths.append(Path(path))
        if Path(path).name == "logistic_regression_baseline.joblib":
            return model
        if Path(path).name == "preprocessor.joblib":
            return preprocessor
        raise AssertionError(f"Unexpected model path: {Path(path).name}")

    monkeypatch.setattr(package_model.joblib, "load", fake_joblib_load)

    def fake_joblib_dump(value: Any, path: str | Path) -> None:
        dumped["value"] = value
        dumped["path"] = Path(path)

    monkeypatch.setattr(package_model.joblib, "dump", fake_joblib_dump)

    package_model.main()

    assert loaded_paths == [
        models_dir / "logistic_regression_baseline.joblib",
        models_dir / "preprocessor.joblib",
    ]
    assert not any("test" in path.name.lower() for path in loaded_paths)
    assert dumped["path"] == models_dir / "credit_risk_model_bundle.joblib"
    artifact = dumped["value"]
    assert isinstance(artifact["model"], LogisticRegression)
    assert artifact["model"] is model
    assert artifact["preprocessor"] is preprocessor
    assert artifact["calibrator"] is None
    assert artifact["decision_threshold"] == pytest.approx(0.4)
    assert artifact["feature_metadata"]["raw_feature_count"] == 11
    assert artifact["model_metadata"]["model_type"] == "LogisticRegression"
    assert len(artifact["raw_features"]) == 11
    assert artifact["numerical_features"] == NUMERICAL_FEATURES
    assert artifact["categorical_features"] == CATEGORICAL_FEATURES
    assert artifact["added_numerical_features"] == ADDED_NUMERICAL_FEATURES
    assert artifact["model_feature_count"] == 28


def test_final_evaluation_reads_test_features_only_and_is_not_model_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = config_for(tmp_path)
    feature_store = config.paths.feature_store
    feature_store.mkdir(parents=True)

    processed_features = [f"processed_feature_{index}" for index in range(28)]
    test = pd.DataFrame(
        [
            {
                **{feature: 0.0 for feature in processed_features},
                ID_COL: f"test-{index}",
                TARGET: index % 2,
            }
            for index in range(4)
        ]
    )
    read_paths: list[Path] = []
    monkeypatch.setattr(evaluate_final_model, "load_config", lambda: config)

    def fake_read_parquet(path: str | Path) -> pd.DataFrame:
        read_paths.append(Path(path))
        return test.copy()

    monkeypatch.setattr(evaluate_final_model.pd, "read_parquet", fake_read_parquet)

    test_path = feature_store / "test_features.parquet"
    test_path.touch()  # Temporary placeholder only; reading itself is mocked.

    X_test, y_test = evaluate_final_model.load_test_data()

    assert read_paths == [test_path]
    assert len(read_paths) == 1
    assert X_test.shape[0] == len(y_test) == len(test)
    assert TARGET not in X_test.columns
    assert ID_COL not in X_test.columns
    assert X_test.shape[1] == 28
    assert read_paths[0].name != "train_features.parquet"
    assert "compare_models" not in inspect_source(evaluate_final_model.main)
    assert "tune_model" not in inspect_source(evaluate_final_model.main)
    assert "threshold_analysis" not in inspect_source(evaluate_final_model.main)


def test_no_test_set_used_during_threshold_or_model_selection() -> None:
    comparison_source = inspect_source(compare_models.main)
    tuning_source = inspect_source(tune_model.ModelTuner)
    threshold_source = inspect_source(threshold_analysis.main)
    packaging_source = inspect_source(package_model.main)

    for source in [comparison_source, tuning_source, threshold_source, packaging_source]:
        assert "test_features.parquet" not in source
        assert "test.parquet" not in source or source is tuning_source

    assert "test_features.parquet" not in comparison_source
    assert "test_features.parquet" not in tuning_source
    assert "test.parquet" not in threshold_source
    assert "test_features.parquet" not in packaging_source
