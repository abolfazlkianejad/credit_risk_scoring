"""Evaluate classification metrics across different thresholds.

This legacy entry point reads training OOF predictions.  It prefers calibrated
probabilities when produced by ``calibrate_model.py`` but can read the original
``probability`` column.  The canonical threshold-selection workflow is
``calibrate_model.py``; this script only regenerates threshold comparisons from
saved OOF predictions.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.evaluation.thresholds import (
    evaluate_thresholds as evaluate_threshold_grid,
    threshold_table_rows,
)


def evaluate_thresholds() -> None:
    """Generate a 0.10-0.90 threshold sweep from saved training OOF data."""

    input_path = Path("reports/metrics/oof_predictions.csv")
    oof_df = pd.read_csv(input_path)

    y_true = oof_df["actual"].to_numpy(dtype=int)

    if "probability_calibrated" in oof_df.columns:
        probabilities = oof_df["probability_calibrated"].to_numpy(dtype=float)
    elif "probability_raw" in oof_df.columns:
        probabilities = oof_df["probability_raw"].to_numpy(dtype=float)
    else:
        probabilities = oof_df["probability"].to_numpy(dtype=float)

    results = evaluate_threshold_grid(y_true, probabilities)

    results_df = pd.DataFrame(threshold_table_rows(results))

    output_path = Path("reports/metrics/threshold_comparison.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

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
