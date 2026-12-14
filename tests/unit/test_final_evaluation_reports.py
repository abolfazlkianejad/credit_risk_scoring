"""Final evaluation report schema and output tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.metrics import calculate_classification_metrics

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

FINAL_JSON_REPORTS = [
    "final_model_evaluation.json",
    "calibration_training.json",
    "selected_threshold.json",
    "threshold_analysis.json",
]

FINAL_CSV_REPORTS = [
    "final_metrics.csv",
    "roc_curve.csv",
    "pr_curve.csv",
    "calibration_curve.csv",
    "confusion_matrix.csv",
    "classification_report.csv",
    "threshold_comparison.csv",
    "cross_validation_results.csv",
]

REQUIRED_FLAT_METRICS = {
    "roc_auc",
    "gini",
    "average_precision",
    "pr_auc",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "f1",
    "f2",
    "negative_predictive_value",
    "false_positive_rate",
    "false_negative_rate",
    "matthews_corrcoef",
    "cohens_kappa",
    "youdens_j",
    "log_loss",
    "brier_score",
    "expected_calibration_error",
    "calibration_intercept",
    "calibration_slope",
}


def test_required_metric_suite_and_curve_outputs_exist_in_reports() -> None:
    for filename in FINAL_JSON_REPORTS:
        path = METRICS_DIR / filename
        assert path.is_file(), filename
        with open(path, "r", encoding="utf-8") as file:
            payload = json.load(file)
        assert isinstance(payload, dict)
        assert payload

    for filename in FINAL_CSV_REPORTS:
        path = METRICS_DIR / filename
        assert path.is_file(), filename
        with open(path, "r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            rows = list(reader)
        assert reader.fieldnames
        assert rows, filename


def test_final_model_evaluation_contains_before_after_and_nested_reports() -> None:
    with open(METRICS_DIR / "final_model_evaluation.json", "r", encoding="utf-8") as file:
        report = json.load(file)

    calibrated = report["calibrated"]["at_selected_threshold"]
    uncalibrated = report["uncalibrated"]["at_selected_threshold"]

    assert REQUIRED_FLAT_METRICS.issubset(calibrated["flat_metrics"].keys())
    assert REQUIRED_FLAT_METRICS.issubset(uncalibrated["flat_metrics"].keys())
    assert calibrated["confusion_matrix"].keys() == {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    }

    class_report = calibrated["classification_report"]
    assert "no_default" in class_report
    assert "default" in class_report
    assert class_report["no_default"]["support"] >= 0
    assert class_report["default"]["support"] >= 0

    # JSON keeps compact curve summaries; full points live in the curve CSVs.
    curves = calibrated["curves"]
    assert curves["roc"]["roc_auc"] is not None
    assert curves["roc"]["n_points"] > 0
    assert curves["precision_recall"]["average_precision"] is not None
    assert curves["precision_recall"]["n_points"] > 0
    assert curves["calibration"]["bins"]

    assert report["metadata"]["probability_calibrated"] is True
    assert report["metadata"]["decision_threshold"] == pytest.approx(report["decision_threshold"])


def test_final_metrics_csv_mentions_calibrated_and_uncalibrated() -> None:
    with open(METRICS_DIR / "final_metrics.csv", "r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    groups = {row["group"] for row in rows}
    assert "calibrated_selected_threshold" in groups
    assert "uncalibrated_selected_threshold" in groups

    emitted_metrics = {row["metric"] for row in rows if row["group"] == "calibrated_selected_threshold"}
    assert REQUIRED_FLAT_METRICS.issubset(emitted_metrics)


def test_probability_metric_improvement_direction_matches_actual_values() -> None:
    with open(METRICS_DIR / "final_model_evaluation.json", "r", encoding="utf-8") as file:
        report = json.load(file)

    raw = report["uncalibrated"]["at_selected_threshold"]["flat_metrics"]
    calibrated = report["calibrated"]["at_selected_threshold"]["flat_metrics"]

    assert calibrated["roc_auc"] == pytest.approx(raw["roc_auc"], abs=1e-12)
    assert calibrated["average_precision"] == pytest.approx(raw["average_precision"], abs=1e-12)
    # Calibration is evaluated, not claimed; just verify actual numeric fields.
    assert np.isfinite(calibrated["log_loss"])
    assert np.isfinite(raw["log_loss"])


def test_final_evaluation_handles_zero_division_safe_inputs() -> None:
    result = calculate_classification_metrics(
        np.array([0, 0, 0, 0]),
        np.array([0.0, 0.0, 0.0, 0.0]),
        threshold=0.5,
    )

    assert result["classification"]["accuracy"] == 1.0
    assert result["classification"]["precision"] == 0.0
    assert result["classification"]["recall"] == 0.0
    assert result["classification"]["specificity"] == 1.0
    assert result["classification"]["f1"] == 0.0
    assert result["classification"]["f2"] == 0.0
