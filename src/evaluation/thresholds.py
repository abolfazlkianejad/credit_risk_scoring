"""Decision-threshold analysis on training-derived out-of-fold predictions.

The selected operating threshold has exactly one canonical source: the
``reports/metrics/selected_threshold.json`` report produced from calibrated
training out-of-fold predictions.  Inference reads it from the packaged model
bundle, which is built from that report.  ``LEGACY_FALLBACK_THRESHOLD`` exists
only so evaluation scripts can run before the calibration workflow has ever
been executed; it is never used to select a model or tune a metric.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.evaluation.metrics import classification_metrics_at_threshold

# Pre-calibration operating point. Only a fallback for missing reports.
LEGACY_FALLBACK_THRESHOLD: float = 0.40

SELECTED_THRESHOLD_FILENAME = "selected_threshold.json"

DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(
    float(value) for value in np.round(np.arange(0.10, 0.9001, 0.05), 2)
)

THRESHOLD_COLUMNS: tuple[str, ...] = (
    "threshold",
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
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
)


def evaluate_thresholds(
    y_true: Iterable[int],
    probabilities: Iterable[float],
    *,
    thresholds: Iterable[float] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate classification metrics across a grid of thresholds."""

    y = np.asarray(list(y_true), dtype=int).ravel()
    p = np.asarray(list(probabilities), dtype=float).ravel()

    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")

    selected_thresholds = (
        list(thresholds) if thresholds is not None else list(DEFAULT_THRESHOLDS)
    )

    if not selected_thresholds:
        raise ValueError("At least one threshold is required.")

    results: list[dict[str, Any]] = []

    for threshold in selected_thresholds:
        metrics = classification_metrics_at_threshold(y, p, float(threshold))
        results.append(
            {
                column: metrics[column]
                for column in THRESHOLD_COLUMNS
                if column in metrics
            }
        )

    return results


def select_threshold(
    results: list[dict[str, Any]],
    *,
    metric: str = "f1",
    tie_breakers: tuple[str, ...] = (
        "balanced_accuracy",
        "precision",
        "recall",
    ),
) -> dict[str, Any]:
    """Select one threshold deterministically from evaluated rows.

    The primary metric is maximized.  Ties are broken by the listed secondary
    metrics, then by the higher threshold for a more conservative operating
    point.  Callers must pass out-of-fold training results, not test results.
    """

    if not results:
        raise ValueError("At least one threshold result is required.")
    if metric not in results[0]:
        raise ValueError(f"Unknown threshold metric: {metric}")

    def sort_key(row: dict[str, Any]) -> tuple[float, ...]:
        values: list[float] = []
        for name in (metric, *tie_breakers):
            value = row.get(name)
            values.append(float(value) if value is not None else float("-inf"))
        values.append(float(row["threshold"]))
        return tuple(values)

    best = max(results, key=sort_key)

    return {
        **best,
        "selection_metric": metric,
        "selection_rule": (
            f"maximize {metric}; tie-break by "
            f"{', '.join(tie_breakers)}; then higher threshold"
        ),
    }


def threshold_table_rows(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return threshold results in a stable CSV column order."""

    return [
        {column: row.get(column) for column in THRESHOLD_COLUMNS}
        for row in results
    ]


def load_selected_threshold(
    metrics_dir: str | Path,
) -> tuple[float, dict[str, Any]]:
    """Load the canonical threshold and its governance metadata.

    Args:
        metrics_dir: Directory containing ``selected_threshold.json``.

    Returns:
        ``(threshold, metadata)``.  Metadata records the selection rule,
        positive class, OOF strategy, folds, random state, model and dataset
        identifiers when the report provides them.

    Raises:
        ValueError: If the stored threshold is not in the open interval (0, 1).
    """

    metrics_path = Path(metrics_dir)
    threshold_path = metrics_path / SELECTED_THRESHOLD_FILENAME

    if not threshold_path.is_file():
        return LEGACY_FALLBACK_THRESHOLD, {
            "source": "legacy_fallback",
            "selection_rule": (
                "pre-calibration fallback; run the calibration workflow to "
                "select a threshold from calibrated training OOF predictions"
            ),
            "selected_threshold": LEGACY_FALLBACK_THRESHOLD,
        }

    with open(threshold_path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    threshold = float(
        payload.get("selected_threshold", LEGACY_FALLBACK_THRESHOLD)
    )

    if not 0.0 < threshold < 1.0:
        raise ValueError(
            f"Selected threshold must be in (0, 1); received {threshold}."
        )

    return threshold, {
        "source": "training_oof_calibrated",
        "positive_class": payload.get("positive_class"),
        "selection_metric": payload.get("selection_metric"),
        "selection_rule": payload.get("selection_rule"),
        "selected_threshold": threshold,
        "selected_metrics": payload.get("selected_metrics"),
        "calibration": payload.get("calibration"),
        "oof_strategy": payload.get("oof_strategy"),
        "oof_folds": payload.get("oof_folds"),
        "random_state": payload.get("random_state"),
        "model_identifier": payload.get("model_identifier"),
        "dataset_identifier": payload.get("dataset_identifier"),
    }
