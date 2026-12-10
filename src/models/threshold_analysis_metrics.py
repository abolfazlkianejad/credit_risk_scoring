"""Evaluate classification metrics across different thresholds."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_thresholds() -> None:
    # Load out-of-fold predictions.
    input_path = Path("reports/metrics/oof_predictions.csv")
    oof_df = pd.read_csv(input_path)

    y_true = oof_df["actual"].to_numpy()
    probabilities = oof_df["probability"].to_numpy()

    # Define thresholds to evaluate.
    thresholds = np.arange(0.10, 0.91, 0.05)

    results = []

    for threshold in thresholds:

        # Convert probabilities into binary predictions.
        y_pred = (probabilities >= threshold).astype(int)

        # Calculate confusion matrix.
        tn, fp, fn, tp = confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).ravel()

        # Calculate evaluation metrics.
        results.append({
            "threshold": round(float(threshold), 2),
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "recall": recall_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "f1": f1_score(
                y_true,
                y_pred,
                zero_division=0,
            ),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        })

    # Convert results into a DataFrame.
    results_df = pd.DataFrame(results)

    # Save results.
    output_path = Path("reports/metrics/threshold_comparison.csv")
    results_df.to_csv(output_path, index=False)

    # Display results.
    print("\n" + "=" * 90)
    print("THRESHOLD COMPARISON")
    print("=" * 90)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    evaluate_thresholds()
