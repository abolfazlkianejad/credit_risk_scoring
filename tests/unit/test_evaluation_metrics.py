"""Correctness and edge-case tests for shared evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import (
    calculate_classification_metrics,
    calibration_curve_data,
    calibration_intercept_slope,
    classification_metrics_at_threshold,
    expected_calibration_error,
    precision_recall_curve_data,
    roc_curve_data,
    safe_divide,
)


def test_known_confusion_matrix_metrics_are_calculated_correctly() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    # Confusion at 0.5: TN=2, FP=1, FN=1, TP=2
    probabilities = np.array([0.1, 0.1, 0.9, 0.1, 0.9, 0.9])

    result = classification_metrics_at_threshold(y_true, probabilities, threshold=0.5)

    assert result["true_negative"] == 2
    assert result["false_positive"] == 1
    assert result["false_negative"] == 1
    assert result["true_positive"] == 2

    assert result["accuracy"] == pytest.approx(4 / 6)
    assert result["balanced_accuracy"] == pytest.approx(4 / 6)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["sensitivity"] == pytest.approx(2 / 3)
    assert result["specificity"] == pytest.approx(2 / 3)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["f2"] == pytest.approx(2 / 3)
    assert result["negative_predictive_value"] == pytest.approx(2 / 3)
    assert result["false_positive_rate"] == pytest.approx(1 / 3)
    assert result["false_negative_rate"] == pytest.approx(1 / 3)
    assert result["matthews_corrcoef"] == pytest.approx(1 / 3)
    assert result["cohens_kappa"] == pytest.approx(1 / 3)
    assert result["youdens_j"] == pytest.approx(1 / 3)


def test_f1_f2_distinguish_recall_weighting() -> None:
    y_true = np.array([1, 1, 1, 0])

    # Construct TN=1 FP=0 FN=2 TP=1 explicitly.
    probabilities = np.array([0.9, 0.1, 0.1, 0.1])

    metrics = classification_metrics_at_threshold(
        y_true,
        probabilities,
        threshold=0.5,
    )

    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 2
    assert metrics["false_positive"] == 0
    assert metrics["true_negative"] == 1
    assert metrics["f1"] == pytest.approx(0.5)
    assert metrics["f2"] == pytest.approx(5 / 13)
    assert metrics["recall"] == pytest.approx(1 / 3)
    assert metrics["precision"] == pytest.approx(1.0)


def test_probability_metrics_match_manual_calculations() -> None:
    y_true = np.array([0, 1, 0, 1])
    probabilities = np.array([0.1, 0.8, 0.3, 0.6])

    result = calculate_classification_metrics(y_true, probabilities, threshold=0.5)
    probability = result["probability"]

    expected_brier = np.mean((probabilities - y_true) ** 2)
    clipped = np.clip(probabilities, 1e-12, 1 - 1e-12)
    expected_log_loss = -np.mean(
        y_true * np.log(clipped) + (1 - y_true) * np.log(1 - clipped)
    )

    assert result["ranking"]["roc_auc"] == pytest.approx(1.0)
    assert result["ranking"]["gini"] == pytest.approx(1.0)
    assert result["ranking"]["average_precision"] == pytest.approx(1.0)
    assert result["ranking"]["pr_auc"] == pytest.approx(1.0)
    assert probability["brier_score"] == pytest.approx(expected_brier)
    assert probability["log_loss"] == pytest.approx(expected_log_loss)
    assert 0.0 <= probability["expected_calibration_error"] <= 1.0
    assert set(result["confusion_matrix"]) == {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    }
    assert result["classification_report"]["no_default"]["support"] == 2
    assert result["classification_report"]["default"]["support"] == 2


def test_curve_outputs_are_finite_and_well_formed() -> None:
    y_true = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    probabilities = np.array([0.1, 0.9, 0.3, 0.7, 0.8, 0.2, 0.6, 0.4])

    roc = roc_curve_data(y_true, probabilities)
    pr = precision_recall_curve_data(y_true, probabilities)
    calibration = calibration_curve_data(y_true, probabilities, n_bins=4)

    assert roc["fpr"][0] == 0.0
    assert roc["tpr"][0] == 0.0
    assert roc["fpr"][-1] == 1.0
    assert roc["tpr"][-1] == 1.0
    assert len(pr["precision"]) == len(pr["recall"]) == len(pr["thresholds"]) + 1
    assert len(pr["precision"]) == len(pr["recall"])
    assert sum(item["count"] for item in calibration["bins"]) == len(y_true)
    assert sum(calibration["count"]) == len(y_true)
    assert np.isfinite(calibration["ece"])


def test_expected_calibration_error_known_bins() -> None:
    y_true = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    ece, bins = expected_calibration_error(y_true, probabilities, n_bins=10)

    assert ece == pytest.approx(0.15)
    assert len(bins) == 10
    assert sum(item["count"] for item in bins) == len(y_true)

    non_empty = [item for item in bins if item["count"] > 0]
    assert len(non_empty) == 4
    assert non_empty[0]["fraction_positive"] == pytest.approx(0.0)
    assert non_empty[0]["mean_predicted"] == pytest.approx(0.1)
    assert non_empty[3]["fraction_positive"] == pytest.approx(1.0)


def test_calibration_intercept_and_slope_for_well_calibrated_probabilities() -> None:
    rng = np.random.default_rng(42)
    probabilities = rng.uniform(0.02, 0.98, size=4000)
    y_true = (rng.random(4000) < probabilities).astype(int)

    intercept_slope = calibration_intercept_slope(y_true, probabilities)

    assert intercept_slope["intercept"] == pytest.approx(0.0, abs=0.15)
    assert intercept_slope["slope"] == pytest.approx(1.0, abs=0.25)


def test_zero_division_and_degenerate_cases_are_safe() -> None:
    assert safe_divide(1, 0) == 0.0
    assert safe_divide(0, 0) == 0.0

    y_true = np.zeros(20, dtype=int)
    probabilities = np.zeros(20, dtype=float)

    result = calculate_classification_metrics(y_true, probabilities, threshold=0.5)
    classification = result["classification"]

    assert classification["accuracy"] == 1.0
    assert classification["recall"] == 0.0
    assert classification["specificity"] == 1.0
    assert classification["precision"] == 0.0
    assert classification["f1"] == 0.0
    assert classification["f2"] == 0.0
    assert classification["negative_predictive_value"] == 1.0
    assert classification["false_positive_rate"] == 0.0
    assert classification["false_negative_rate"] == 0.0
    assert classification["youdens_j"] == 0.0

    assert result["ranking"]["roc_auc"] is None
    assert result["ranking"]["average_precision"] is None
    assert result["probability"]["calibration_intercept"] is None
    assert result["probability"]["calibration_slope"] is None


@pytest.mark.parametrize(
    ("y_true", "probabilities"),
    [
        (np.zeros(12, dtype=int), np.zeros(12, dtype=float)),
        (np.ones(12, dtype=int), np.ones(12, dtype=float)),
        # One-class truth with two-class predictions.
        (np.zeros(12, dtype=int), np.array([0.2, 0.8] * 6, dtype=float)),
        # Two-class truth with one-class predictions.
        (np.array([0, 1] * 6, dtype=int), np.zeros(12, dtype=float)),
    ],
)
def test_degenerate_confusion_cases_have_two_by_two_shape_without_warnings(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    import warnings

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = calculate_classification_metrics(y_true, probabilities, threshold=0.5)
        direct = classification_metrics_at_threshold(y_true, probabilities, threshold=0.5)

    user_warnings = [
        warning for warning in captured if issubclass(warning.category, UserWarning)
    ]
    assert user_warnings == [], [str(warning.message) for warning in user_warnings]

    for metrics in (result["classification"], direct):
        assert set(metrics) >= {
            "true_negative",
            "false_positive",
            "false_negative",
            "true_positive",
        }

    confusion = result["confusion_matrix"]
    assert set(confusion) == {
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
    }
    assert sum(confusion.values()) == len(y_true)

    # Classification report always has both named classes.
    report = result["classification_report"]
    assert "no_default" in report
    assert "default" in report


def test_empty_inputs_follow_the_documented_contract() -> None:
    empty = np.array([], dtype=float)

    # Full evaluation requires at least one sample.
    with pytest.raises(ValueError, match="At least one sample"):
        calculate_classification_metrics(np.array([], dtype=int), empty, threshold=0.5)

    # Threshold metrics require at least one sample.
    with pytest.raises(ValueError, match="At least one sample"):
        classification_metrics_at_threshold(np.array([], dtype=int), empty, 0.5)

    # Curve/reliability helpers return safe empty structures.
    from src.evaluation.metrics import (
        calibration_curve_data,
        precision_recall_curve_data,
        roc_curve_data,
    )

    assert roc_curve_data(np.array([], dtype=int), empty)["fpr"] == []
    assert precision_recall_curve_data(np.array([], dtype=int), empty)["precision"] == []
    assert calibration_curve_data(np.array([], dtype=int), empty)["bins"] == []


def test_invalid_probabilities_and_thresholds_are_rejected() -> None:
    y = np.array([0, 1])
    p = np.array([0.2, 0.8])

    with pytest.raises(ValueError, match="threshold"):
        classification_metrics_at_threshold(y, p, threshold=1.2)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        calculate_classification_metrics(y, np.array([0.2, 1.2]), threshold=0.5)
    with pytest.raises(ValueError, match="finite"):
        calculate_classification_metrics(y, np.array([0.2, np.nan]), threshold=0.5)
    with pytest.raises(ValueError, match="same length"):
        calculate_classification_metrics(y, np.array([0.2]), threshold=0.5)
