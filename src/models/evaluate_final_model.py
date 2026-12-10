"""Final evaluation of the selected credit risk model."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.config_loader import load_config

# Selected using out-of-fold predictions.
DECISION_THRESHOLD: float = 0.40


def load_test_data() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load test features reserved for final evaluation.

    Returns:
        X_test: Processed test features.
        y_test: Actual binary target labels.
    """

    config = load_config()

    test_path = (
        Path(config.paths.feature_store) / "test_features.parquet"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {test_path}"
        )

    test_df = pd.read_parquet(test_path)

    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    X_test = test_df.drop(
        columns=[target_col, id_col]
    )

    y_test = test_df[target_col].astype(int)

    return X_test, y_test


def calculate_final_metrics(
    y_true: pd.Series,
    probabilities: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    """
    Calculate final classification and ranking metrics.

    Args:
        y_true: Actual binary labels.
        probabilities: Predicted default probabilities.
        threshold: Classification decision threshold.

    Returns:
        Dictionary containing final evaluation metrics.
    """

    y_pred = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    roc_auc = roc_auc_score(y_true, probabilities)

    metrics = {
        "decision_threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, y_pred, zero_division=0)
        ),
        "roc_auc": float(roc_auc),
        "gini_coefficient": float(2 * roc_auc - 1),
        "pr_auc": float(
            average_precision_score(y_true, probabilities)
        ),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }

    return metrics


def main() -> None:
    """Run final evaluation and persist the results."""

    config = load_config()

    print("=" * 65)
    print("FINAL CREDIT RISK MODEL EVALUATION")
    print("=" * 65)

    # Load test data for final evaluation only.
    X_test, y_test = load_test_data()

    print(f"Test samples: {len(X_test)}")
    print(f"Test features: {X_test.shape[1]}")

    # Load selected model.
    model_path = (
        Path(config.paths.models_dir)
        / "logistic_regression_baseline.joblib"
    )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    model = joblib.load(model_path)

    if model.n_features_in_ != X_test.shape[1]:
        raise ValueError(
            "Model and test feature dimensions do not match. "
            f"Model expects {model.n_features_in_}, "
            f"but test data contains {X_test.shape[1]}."
        )

    # Generate default probabilities.
    probabilities = model.predict_proba(X_test)[:, 1]

    # Calculate final metrics.
    metrics = calculate_final_metrics(
        y_true=y_test,
        probabilities=probabilities,
        threshold=DECISION_THRESHOLD,
    )

    # Print results.
    print("\nFINAL METRICS")
    print("-" * 65)

    for metric, value in metrics.items():

        if metric == "confusion_matrix":
            continue

        if isinstance(value, float):
            print(f"{metric:<25}: {value:.4f}")
        else:
            print(f"{metric:<25}: {value}")

    print("\nCONFUSION MATRIX")
    print("-" * 65)

    for key, value in metrics["confusion_matrix"].items():
        print(f"{key:<25}: {value}")

    # Save evaluation report.
    output_dir = Path(config.paths.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "final_model_evaluation.json"

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            metrics,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n" + "=" * 65)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Report saved to: {output_path}")


if __name__ == "__main__":
    main()