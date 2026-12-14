"""Fit out-of-fold Platt calibration and select the decision threshold.

This script is part of the training workflow.  It reads the training split
only, generates out-of-fold probabilities with stratified cross-validation,
fits a Platt calibrator on those predictions, and selects an operating
threshold from the calibrated out-of-fold predictions.  The final test split is
never read here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from src.calibration import PlattCalibrator
from src.data.config_loader import load_config
from src.evaluation.metrics import (
    calculate_classification_metrics,
    compact_curves,
)
from src.evaluation.thresholds import (
    evaluate_thresholds,
    select_threshold,
    threshold_table_rows,
)
from src.features.build_features import FeaturePipelineBuilder
from src.models.oof import (
    generate_oof_probabilities,
    get_feature_columns,
    load_training_raw_features,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def main() -> None:
    """Run calibration and threshold selection on training-only OOF data."""

    config = load_config()
    random_state = config.project.random_state

    models_dir = Path(config.paths.models_dir)
    metrics_dir = Path(config.paths.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "logistic_regression_baseline.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained baseline model not found: {model_path}. "
            "Run the training workflow first."
        )

    base_model = joblib.load(model_path)
    builder = FeaturePipelineBuilder(config)

    X_raw, y = load_training_raw_features(config)
    numerical_columns, categorical_columns = get_feature_columns(config)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    print("=" * 72)
    print("OOF PROBABILITY CALIBRATION AND THRESHOLD SELECTION")
    print("=" * 72)
    print(f"Training samples: {len(y)}")
    print(f"Default rate:      {y.mean():.4f}")
    print("Generating out-of-fold probabilities (training split only)...")

    oof_raw = generate_oof_probabilities(
        clone(base_model),
        X_raw,
        y,
        builder,
        cv=cv,
        numerical_columns=numerical_columns,
        categorical_columns=categorical_columns,
    )

    calibrator = PlattCalibrator(random_state=random_state)
    calibrator.fit(oof_raw, y)
    oof_calibrated = calibrator.transform(oof_raw)

    # Compare probability quality before and after calibration at a neutral
    # reference threshold.  Threshold-dependent metrics are not evidence of
    # better ranking; ranking metrics are reported unchanged.
    reference_threshold = 0.5
    raw_oof_metrics = calculate_classification_metrics(
        y,
        oof_raw,
        threshold=reference_threshold,
    )
    calibrated_oof_metrics = calculate_classification_metrics(
        y,
        oof_calibrated,
        threshold=reference_threshold,
    )

    threshold_results = evaluate_thresholds(y, oof_calibrated)
    selected = select_threshold(threshold_results, metric="f1")

    print("\nCalibration parameters:")
    print(f"  slope:     {calibrator.slope_:.6f}")
    print(f"  intercept: {calibrator.intercept_:.6f}")

    print("\nOOF probability quality (reference threshold = 0.50):")
    print(
        "  Metric                         Raw       Calibrated"
    )
    for metric_name in (
        "brier_score",
        "log_loss",
        "expected_calibration_error",
        "calibration_intercept",
        "calibration_slope",
        "roc_auc",
        "average_precision",
    ):
        raw_value = raw_oof_metrics["flat_metrics"].get(metric_name)
        calibrated_value = calibrated_oof_metrics["flat_metrics"].get(metric_name)
        print(
            f"  {metric_name:<30}"
            f"{_format(raw_value):>12}"
            f"{_format(calibrated_value):>16}"
        )

    print("\nSelected threshold:")
    print(f"  threshold:  {selected['threshold']:.2f}")
    print(f"  selection:  {selected['selection_rule']}")
    print(f"  OOF F1:     {_format(selected['f1'])}")
    print(f"  OOF recall: {_format(selected['recall'])}")
    print(f"  OOF FPR:    {_format(selected['false_positive_rate'])}")

    # Persist the calibrator separately and inside the eventual bundle.
    calibrator_path = models_dir / "probability_calibrator.joblib"
    joblib.dump(calibrator, calibrator_path)

    threshold_frame = pd.DataFrame(threshold_table_rows(threshold_results))
    threshold_frame.to_csv(metrics_dir / "threshold_comparison.csv", index=False)

    oof_frame = pd.DataFrame(
        {
            "actual": y.to_numpy(),
            "probability_raw": oof_raw,
            "probability_calibrated": oof_calibrated,
        }
    )
    oof_frame.to_csv(metrics_dir / "oof_predictions.csv", index=False)

    calibration_payload: dict[str, Any] = {
        "dataset": "training_oof",
        "n_samples": int(len(y)),
        "default_rate": float(y.mean()),
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "n_splits": int(cv.n_splits),
            "shuffle": True,
            "random_state": random_state,
        },
        "calibrator": calibrator.metadata(),
        "reference_threshold": reference_threshold,
        "uncalibrated": {
            "ranking": raw_oof_metrics["ranking"],
            "probability": raw_oof_metrics["probability"],
            "flat_metrics": raw_oof_metrics["flat_metrics"],
            "curves": compact_curves(raw_oof_metrics["curves"]),
        },
        "calibrated": {
            "ranking": calibrated_oof_metrics["ranking"],
            "probability": calibrated_oof_metrics["probability"],
            "flat_metrics": calibrated_oof_metrics["flat_metrics"],
            "curves": compact_curves(calibrated_oof_metrics["curves"]),
        },
        "notes": [
            "Platt scaling was fitted on training OOF predictions only.",
            "The final test split was not used for fitting or selection.",
            "A monotonic calibrator should not change ROC-AUC or AP; "
            "observed ranking metrics are reported as-is.",
        ],
    }
    _write_json(metrics_dir / "calibration_training.json", calibration_payload)

    threshold_payload: dict[str, Any] = {
        "dataset": "training_oof_calibrated",
        "dataset_identifier": "train_split",
        "model_identifier": f"{type(base_model).__name__} (packaged baseline)",
        "positive_class": "default (loan_status == 1)",
        "oof_strategy": "StratifiedKFold",
        "oof_folds": int(cv.n_splits),
        "random_state": random_state,
        "selected_threshold": float(selected["threshold"]),
        "selection_metric": selected["selection_metric"],
        "selection_rule": selected["selection_rule"],
        "selected_metrics": selected,
        "calibration": calibrator.metadata(),
        "thresholds_evaluated": [float(row["threshold"]) for row in threshold_results],
        "notes": [
            "Threshold selection used calibrated training OOF predictions only.",
            "The final test split was not used for threshold selection.",
            "The selected threshold lives on the calibrated probability scale; "
            "it is not interchangeable with the pre-calibration operating point.",
            "Maximizing F1 is not equivalent to optimizing business costs; "
            "real lending policy must set explicit false-positive and "
            "false-negative costs.",
        ],
    }
    _write_json(metrics_dir / "threshold_analysis.json", threshold_payload)
    _write_json(metrics_dir / "selected_threshold.json", threshold_payload)

    print(f"\nCalibrator saved to: {calibrator_path}")
    print(f"Threshold results saved to: {metrics_dir / 'threshold_comparison.csv'}")
    print(f"Selected threshold saved to: {metrics_dir / 'selected_threshold.json'}")
    print("=" * 72)


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, np.integer)):
        return f"{int(value)}"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
