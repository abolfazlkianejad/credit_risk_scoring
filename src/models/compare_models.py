"""Compare candidate classification models without accessing final test data."""

from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from src.data.config_loader import load_config


def _calculate_prediction_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    """Calculate classification and ranking metrics from predictions."""

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }


def calculate_metrics(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Calculate metrics for an already-fitted model on supplied data."""

    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]
    return _calculate_prediction_metrics(y, y_pred, y_prob)


def calculate_cv_metrics(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Evaluate one candidate with preprocessing fitted inside each train fold."""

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

    for train_idx, val_idx in cv.split(X_reset, y_reset):
        X_train = X_engineered.iloc[train_idx]
        X_val = X_engineered.iloc[val_idx]
        y_train = y_reset.iloc[train_idx]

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
        oof_prob[val_idx] = fold_model.predict_proba(X_val_processed)[:, 1]

    return _calculate_prediction_metrics(y_reset, oof_pred, oof_prob)


def main() -> None:
    """Compare candidates using training-only stratified cross-validation."""

    config = load_config()

    primary_data = Path(config.paths.primary_data)
    models_dir = Path(config.paths.models_dir)

    target = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # Final test data is deliberately not read. Model comparison uses train only.
    train_df = pd.read_parquet(primary_data / "train.parquet")

    X_train = train_df.drop(columns=[target, id_col]).reset_index(drop=True)
    y_train = train_df[target].astype(int).reset_index(drop=True)

    models = {
        "Logistic Regression": LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=config.project.random_state,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            random_state=config.project.random_state,
            verbose=-1,
        ),
    }

    optimized_path = models_dir / "optimized_lightgbm_model.joblib"
    optimized_model: lgb.LGBMClassifier = joblib.load(optimized_path)
    optimized_params = optimized_model.get_params()
    models["Optimized LightGBM"] = lgb.LGBMClassifier(**optimized_params)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config.project.random_state,
    )

    results: dict[str, dict[str, Any]] = {}

    for name, model in models.items():
        print(f"\nEvaluating training-only CV: {name}")
        results[name] = calculate_cv_metrics(
            model,
            X_train,
            y_train,
            cv=cv,
        )

    for name, scores in results.items():
        print("\n" + "=" * 65)
        print(name)
        print("=" * 65)

        for metric in scores:
            if metric == "confusion_matrix":
                continue
            print(f"{metric:<20}CV: {scores[metric]:.4f}")

        print("\nCV Confusion Matrix (all training OOF/fold predictions):")
        print(scores["confusion_matrix"])

    leader = max(results, key=lambda name: results[name]["roc_auc"])
    print(f"\nTraining-only CV ROC-AUC leader: {leader}")

    if "Optimized LightGBM" in results:
        print(
            "Note: Optimized LightGBM hyperparameters were pre-tuned on the "
            "full training split; this CV re-evaluation is not nested-CV "
            "unbiased. No final test data were accessed."
        )


if __name__ == "__main__":
    main()
