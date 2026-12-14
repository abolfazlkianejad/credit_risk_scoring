"""Compare candidate classification models without accessing final test data.

All candidates share identical stratified folds and per-fold preprocessing.
Feature engineering and preprocessing are applied inside each fold; no final
test split is read.  Aggregate results include both mean/std across folds and
OOF (all validation rows pooled) metrics.
"""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.config_loader import load_config
from src.evaluation.metrics import calculate_classification_metrics

# Required evaluation metrics.  Extra diagnostics are also retained per fold.
PRIMARY_COMPARISON_METRICS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "f1",
    "balanced_accuracy",
    "brier_score",
)

SECONDARY_COMPARISON_METRICS: tuple[str, ...] = (
    "pr_auc",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f2",
    "negative_predictive_value",
    "false_positive_rate",
    "false_negative_rate",
    "matthews_corrcoef",
    "cohens_kappa",
    "youdens_j",
    "log_loss",
)

COMPARISON_METRICS: tuple[str, ...] = (
    *PRIMARY_COMPARISON_METRICS,
    *SECONDARY_COMPARISON_METRICS,
)


def _calculate_prediction_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calculate classification and ranking metrics from predictions."""

    metrics = calculate_classification_metrics(
        y_true=np.asarray(y_true, dtype=int),
        probabilities=np.asarray(y_prob, dtype=float),
        threshold=0.5,
    )

    flat = metrics["flat_metrics"]
    confusion = metrics["confusion_matrix"]

    return {
        "accuracy": flat["accuracy"],
        "precision": flat["precision"],
        "recall": flat["recall"],
        "f1": flat["f1"],
        "roc_auc": flat["roc_auc"],
        "pr_auc": flat["average_precision"],
        "confusion_matrix": [
            [confusion["true_negative"], confusion["false_positive"]],
            [confusion["false_negative"], confusion["true_positive"]],
        ],
        **{
            key: flat[key]
            for key in (
                "balanced_accuracy",
                "specificity",
                "f2",
                "negative_predictive_value",
                "false_positive_rate",
                "false_negative_rate",
                "matthews_corrcoef",
                "cohens_kappa",
                "youdens_j",
                "brier_score",
                "log_loss",
                "average_precision",
            )
        },
    }


def calculate_metrics(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Calculate metrics for an already-fitted model on supplied data."""

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return _calculate_prediction_metrics(y, y_pred, y_prob)


def _fold_metric_values(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | None]:
    """Calculate per-fold metrics at the shared reference threshold."""

    values: dict[str, float | None] = {}

    cls = calculate_classification_metrics(
        y_true=y_true,
        probabilities=probabilities,
        threshold=0.5,
    )

    flat = cls["flat_metrics"]

    # calculate_classification_metrics uses average_precision; map names.
    for name in COMPARISON_METRICS:
        if name == "average_precision":
            values[name] = flat.get("average_precision")
        elif name in flat:
            values[name] = flat[name]

    try:
        values["log_loss"] = float(log_loss(y_true, probabilities, labels=[0, 1]))
    except ValueError:
        values["log_loss"] = None

    try:
        values["brier_score"] = float(brier_score_loss(y_true, probabilities))
    except ValueError:
        values["brier_score"] = None

    if np.unique(y_true).size >= 2:
        values["roc_auc"] = float(roc_auc_score(y_true, probabilities))
        values["average_precision"] = float(
            average_precision_score(y_true, probabilities)
        )
    else:
        values["roc_auc"] = None
        values["average_precision"] = None

    return {name: values.get(name) for name in COMPARISON_METRICS}


def calculate_cv_metrics(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Evaluate one candidate with preprocessing fitted inside each train fold.

    Returns backward-compatible pooled OOF metrics plus per-fold rows used for
    mean/std aggregation.
    """

    X_reset = X.reset_index(drop=True)
    y_reset = y.astype(int).reset_index(drop=True)

    # Imported here to keep the module's public metric helper lightweight.
    from src.features.build_features import FeaturePipelineBuilder

    config = load_config()
    builder = FeaturePipelineBuilder(config)
    X_engineered = builder.engineer_domain_features(X_reset)

    num_cols = [
        *config.schema_info.numerical_features,
        "loan_to_income_ratio",
        "loan_per_emp_year",
        "risk_burden_index",
    ]
    cat_cols = list(config.schema_info.categorical_features)

    oof_pred = np.zeros(len(y_reset), dtype=int)
    oof_prob = np.zeros(len(y_reset), dtype=float)
    fold_metrics: list[dict[str, Any]] = []

    for fold_index, (train_idx, val_idx) in enumerate(
        cv.split(X_reset, y_reset),
        start=1,
    ):
        X_train = X_engineered.iloc[train_idx]
        X_val = X_engineered.iloc[val_idx]
        y_train = y_reset.iloc[train_idx]
        y_val = y_reset.iloc[val_idx].to_numpy(dtype=int)

        fold_preprocessor = builder.build_preprocessor(num_cols, cat_cols)
        X_train_processed = fold_preprocessor.fit_transform(X_train)
        X_val_processed = fold_preprocessor.transform(X_val)

        fold_model = clone(model)
        fold_model.fit(X_train_processed, y_train)

        classes = [int(value) for value in np.asarray(fold_model.classes_).tolist()]
        if classes != [0, 1]:
            raise ValueError(
                f"Expected fitted classes [0, 1] with 1=default; got {classes}."
            )

        oof_pred[val_idx] = fold_model.predict(X_val_processed)
        probabilities = fold_model.predict_proba(X_val_processed)[:, 1]
        oof_prob[val_idx] = probabilities

        fold_metrics.append(
            {
                "fold": fold_index,
                **_fold_metric_values(y_val, probabilities),
            }
        )

    pooled = _calculate_prediction_metrics(y_reset, oof_pred, oof_prob)
    # `_calculate_prediction_metrics` maps average precision into pr_auc; make
    # sure `average_precision` is also present for downstream reports.
    pooled.setdefault("average_precision", pooled.get("pr_auc"))

    return {
        **pooled,
        "fold_metrics": fold_metrics,
    }


def aggregate_fold_metrics(
    model_name: str,
    fold_metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return one mean/std row per metric for a candidate."""

    rows: list[dict[str, Any]] = []

    for metric in COMPARISON_METRICS:
        values = [
            float(row[metric])
            for row in fold_metrics
            if row.get(metric) is not None
            and np.isfinite(float(row[metric]))
        ]

        if values:
            mean = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        else:
            mean = None
            std = None

        rows.append(
            {
                "Model": model_name,
                "Metric": metric,
                "Mean": mean,
                "Std": std,
                "Valid Folds": len(values),
            }
        )

    return rows


def _candidate_models(config: Any, models_dir: Path) -> dict[str, Any]:
    """Build a consistent candidate set; include optional models when installed."""

    random_state = int(config.project.random_state)

    candidates: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            class_weight="balanced",
            random_state=random_state,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
            n_jobs=-1,
        ),
    }

    # Preserve the existing tuned candidate when its artifact is available.
    optimized_path = models_dir / "optimized_lightgbm_model.joblib"
    if optimized_path.is_file():
        optimized_model: lgb.LGBMClassifier = joblib.load(optimized_path)
        optimized_params = optimized_model.get_params()
        optimized_params["n_jobs"] = -1
        optimized_params["verbose"] = -1
        candidates["Optimized LightGBM"] = lgb.LGBMClassifier(**optimized_params)

    if find_spec("xgboost") is not None:
        from xgboost import XGBClassifier

        candidates["XGBoost"] = XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            min_child_weight=2,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
            tree_method="hist",
        )

    return candidates


def main() -> None:
    """Compare candidates using training-only stratified cross-validation."""

    config = load_config()

    primary_data = Path(config.paths.primary_data)
    models_dir = Path(config.paths.models_dir)
    metrics_dir = Path(config.paths.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    target = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # Final test data is deliberately not read. Model comparison uses train only.
    train_df = pd.read_parquet(primary_data / "train.parquet")

    X_train = train_df.drop(columns=[target, id_col]).reset_index(drop=True)
    y_train = train_df[target].astype(int).reset_index(drop=True)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config.project.random_state,
    )

    models = _candidate_models(config, models_dir)

    print("=" * 72)
    print("TRAINING-ONLY CROSS-VALIDATION MODEL COMPARISON")
    print("=" * 72)
    print(f"Training samples: {len(X_train)}")
    print(f"Candidates: {', '.join(models)}")
    print("Shared folds; per-fold preprocessing; no test-set access.")

    results: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for name, model in models.items():
        print(f"\nEvaluating training-only CV: {name}")

        metrics = calculate_cv_metrics(
            model,
            X_train,
            y_train,
            cv=cv,
        )
        results[name] = metrics

        fold_metrics = metrics.get("fold_metrics", [])
        summary_rows.extend(aggregate_fold_metrics(name, fold_metrics))

        for row in fold_metrics:
            fold_rows.append({"Model": name, **row})

        print(
            "  Pooled OOF "
            + " ".join(
                f"{metric}={_format(metrics.get(metric))}"
                for metric in PRIMARY_COMPARISON_METRICS
            )
        )

    summary_frame = pd.DataFrame(summary_rows)
    summary_frame.to_csv(metrics_dir / "cross_validation_results.csv", index=False)

    if fold_rows:
        pd.DataFrame(fold_rows).to_csv(
            metrics_dir / "cross_validation_fold_results.csv",
            index=False,
        )

    pooled_rows: list[dict[str, Any]] = []
    for name, scores in results.items():
        for metric in COMPARISON_METRICS:
            pooled_rows.append(
                {
                    "Model": name,
                    "Metric": metric,
                    "OOF Value": scores.get(metric),
                }
            )
        pooled_rows.append(
            {
                "Model": name,
                "Metric": "confusion_matrix",
                "OOF Value": scores["confusion_matrix"],
            }
        )

    pd.DataFrame(pooled_rows).to_csv(
        metrics_dir / "cross_validation_oof_results.csv",
        index=False,
    )

    # Display concise tables.
    print("\n" + "=" * 72)
    print("MEAN +/- STD ACROSS FOLDS (reference threshold 0.50)")
    print("=" * 72)

    for metric in PRIMARY_COMPARISON_METRICS:
        print(f"\n{metric}")
        rows = [row for row in summary_rows if row["Metric"] == metric]
        lower_is_better = metric in {"brier_score", "log_loss"}
        for row in sorted(
            rows,
            key=lambda item: (
                item["Mean"] if item["Mean"] is not None else float("inf")
            ),
            reverse=not lower_is_better,
        ):
            mean = _format(row["Mean"])
            std = _format(row["Std"])
            print(f"  {row['Model']:<28} {mean:>10} +/- {std:<10}")

    roc_rows = [row for row in summary_rows if row["Metric"] == "roc_auc" and row["Mean"] is not None]
    if roc_rows:
        leader = max(roc_rows, key=lambda row: float(row["Mean"]))
        print(f"\nTraining-only CV ROC-AUC leader (mean across folds): {leader['Model']}")
        print(
            "Production packaging currently selects Logistic Regression; "
            "check whether any leader offers a meaningful, stable improvement "
            "before adding complexity."
        )
        print(
            "Caveat: 'Optimized LightGBM' hyperparameters were tuned on the "
            "full training split, so its CV score is EXPLORATORY and not "
            "nested-CV unbiased. Treat it as optimistic."
        )

    print("\n" + "=" * 72)
    print(f"Summary saved to: {metrics_dir / 'cross_validation_results.csv'}")
    print(f"Per-fold results saved to: {metrics_dir / 'cross_validation_fold_results.csv'}")
    print(f"Pooled OOF results saved to: {metrics_dir / 'cross_validation_oof_results.csv'}")


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (list, dict)):
        return str(value)
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
