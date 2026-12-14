"""Credit-risk evaluation metrics and curve generation.

The functions in this module are the single source of truth for evaluation
metrics used by training, threshold analysis, final evaluation, and the
Streamlit performance dashboard.  Every metric is computed defensively so a
degenerate split (for example, a threshold that predicts no positives) returns
``0.0`` or ``None`` instead of raising a division-by-zero error.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROBABILITY_EPSILON = 1e-12
DEFAULT_ECE_BINS = 10


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def safe_divide(numerator: float, denominator: float) -> float:
    """Return ``numerator / denominator`` or ``0.0`` for a zero denominator."""

    if denominator == 0:
        return 0.0
    return float(numerator) / float(denominator)


def _as_float(value: Any) -> float | None:
    """Convert a metric to a finite Python float, or ``None`` when undefined."""

    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(result):
        return None
    return result


def _as_int(value: Any) -> int:
    return int(value)


def _logit(probabilities: np.ndarray, epsilon: float = PROBABILITY_EPSILON) -> np.ndarray:
    """Return the log-odds of clipped probabilities."""

    clipped = np.clip(np.asarray(probabilities, dtype=float), epsilon, 1.0 - epsilon)
    return np.log(clipped / (1.0 - clipped))


def _binary_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "true_negative": _as_int(tn),
        "false_positive": _as_int(fp),
        "false_negative": _as_int(fn),
        "true_positive": _as_int(tp),
    }


# ---------------------------------------------------------------------------
# Probability-quality metrics
# ---------------------------------------------------------------------------


def expected_calibration_error(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute equal-width Expected Calibration Error (ECE).

    The ECE is the weighted average absolute gap between mean predicted
    probability and observed default frequency in each probability bin.
    Empty bins are reported with ``count=0`` and do not contribute.
    """

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")
    if y.shape[0] == 0:
        return 0.0, []
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # np.digitize returns 0..n_bins for interior edges; clip the final bin.
    bin_ids = np.clip(
        np.digitize(p, edges[1:-1], right=False),
        0,
        n_bins - 1,
    )

    total = y.shape[0]
    ece = 0.0
    details: list[dict[str, Any]] = []

    for bin_index in range(n_bins):
        mask = bin_ids == bin_index
        count = int(mask.sum())
        lower = float(edges[bin_index])
        upper = float(edges[bin_index + 1])

        if count == 0:
            details.append(
                {
                    "bin": bin_index,
                    "lower": lower,
                    "upper": upper,
                    "count": 0,
                    "mean_predicted": None,
                    "fraction_positive": None,
                    "absolute_gap": None,
                    "weight": 0.0,
                }
            )
            continue

        mean_predicted = float(p[mask].mean())
        fraction_positive = float(y[mask].mean())
        gap = abs(mean_predicted - fraction_positive)
        weight = count / total
        ece += weight * gap

        details.append(
            {
                "bin": bin_index,
                "lower": lower,
                "upper": upper,
                "count": count,
                "mean_predicted": mean_predicted,
                "fraction_positive": fraction_positive,
                "absolute_gap": gap,
                "weight": weight,
            }
        )

    return float(ece), details


def calibration_intercept_slope(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float | None]:
    """Estimate calibration intercept and slope via logistic recalibration.

    A well-calibrated model has intercept close to ``0`` and slope close to
    ``1``.  The regression uses the logit of the predicted probability as the
    only covariate.  ``None`` is returned if the sample contains only one
    class or the fit is numerically degenerate.
    """

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")
    if y.shape[0] == 0 or np.unique(y).size < 2:
        return {"intercept": None, "slope": None}

    logits = _logit(p).reshape(-1, 1)

    try:
        model = LogisticRegression(
            C=1_000_000.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )
        model.fit(logits, y)
        intercept = float(model.intercept_[0])
        slope = float(model.coef_[0][0])
    except (ValueError, FloatingPointError):
        return {"intercept": None, "slope": None}

    return {
        "intercept": _as_float(intercept),
        "slope": _as_float(slope),
    }


# ---------------------------------------------------------------------------
# Classification metrics at one threshold
# ---------------------------------------------------------------------------


def classification_metrics_at_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute threshold-dependent classification metrics safely."""

    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be in [0, 1].")

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")
    if y.shape[0] == 0:
        raise ValueError("At least one sample is required.")

    y_pred = (p >= float(threshold)).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    tn_i, fp_i, fn_i, tp_i = (int(tn), int(fp), int(fn), int(tp))

    sensitivity = safe_divide(tp_i, tp_i + fn_i)
    specificity = safe_divide(tn_i, tn_i + fp_i)
    precision = safe_divide(tp_i, tp_i + fp_i)
    npv = safe_divide(tn_i, tn_i + fn_i)

    n_samples = tn_i + fp_i + fn_i + tp_i
    mcc_denominator = float(
        np.sqrt(
            (tp_i + fp_i)
            * (tp_i + fn_i)
            * (tn_i + fp_i)
            * (tn_i + fn_i)
        )
    )
    mcc = safe_divide(
        tp_i * tn_i - fp_i * fn_i,
        mcc_denominator,
    )

    observed_agreement = safe_divide(tn_i + tp_i, n_samples)
    predicted_positive_rate = safe_divide(tp_i + fp_i, n_samples)
    actual_positive_rate = safe_divide(tp_i + fn_i, n_samples)
    predicted_negative_rate = safe_divide(tn_i + fn_i, n_samples)
    actual_negative_rate = safe_divide(tn_i + fp_i, n_samples)
    expected_agreement = (
        predicted_positive_rate * actual_positive_rate
        + predicted_negative_rate * actual_negative_rate
    )
    cohens_kappa = safe_divide(
        observed_agreement - expected_agreement,
        1.0 - expected_agreement,
    )

    return {
        "threshold": float(threshold),
        "accuracy": _as_float(accuracy_score(y, y_pred)),
        # Binary balanced accuracy = mean of sensitivity and specificity.
        # This is identical to sklearn for two-class inputs and remains
        # well-defined (via safe_divide) when a class is absent.
        "balanced_accuracy": _as_float(
            (sensitivity + specificity) / 2.0
        ),
        "precision": _as_float(precision),
        "recall": _as_float(sensitivity),
        "sensitivity": _as_float(sensitivity),
        "specificity": _as_float(specificity),
        "f1": _as_float(f1_score(y, y_pred, zero_division=0)),
        "f2": _as_float(fbeta_score(y, y_pred, beta=2.0, zero_division=0)),
        "negative_predictive_value": _as_float(npv),
        "false_positive_rate": _as_float(safe_divide(fp_i, fp_i + tn_i)),
        "false_negative_rate": _as_float(safe_divide(fn_i, fn_i + tp_i)),
        "matthews_corrcoef": _as_float(mcc),
        "cohens_kappa": _as_float(cohens_kappa),
        "youdens_j": _as_float(sensitivity + specificity - 1.0),
        "true_negative": tn_i,
        "false_positive": fp_i,
        "false_negative": fn_i,
        "true_positive": tp_i,
        "n_samples": int(y.shape[0]),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Curve data
# ---------------------------------------------------------------------------


def roc_curve_data(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Return ROC curve points and ROC-AUC/Gini."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    if np.unique(y).size < 2:
        return {
            "roc_auc": None,
            "gini": None,
            "fpr": [],
            "tpr": [],
            "thresholds": [],
        }

    fpr, tpr, thresholds = roc_curve(y, p)
    roc_auc = _as_float(roc_auc_score(y, p))

    return {
        "roc_auc": roc_auc,
        "gini": _as_float(2.0 * roc_auc - 1.0) if roc_auc is not None else None,
        "fpr": [float(value) for value in fpr],
        "tpr": [float(value) for value in tpr],
        "thresholds": [float(value) for value in thresholds],
    }


def precision_recall_curve_data(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, Any]:
    """Return precision-recall curve points, AP, and trapezoidal PR-AUC."""

    y = np.asarray(y_true, dtype=int)
    p = np.asarray(probabilities, dtype=float)

    if np.unique(y).size < 2:
        return {
            "average_precision": None,
            "pr_auc": None,
            "precision": [],
            "recall": [],
            "thresholds": [],
        }

    precision, recall, thresholds = precision_recall_curve(y, p)

    average_precision = _as_float(average_precision_score(y, p))
    pr_auc = _as_float(auc(recall, precision))

    return {
        "average_precision": average_precision,
        "pr_auc": pr_auc,
        "precision": [float(value) for value in precision],
        "recall": [float(value) for value in recall],
        "thresholds": [float(value) for value in thresholds],
    }


def calibration_curve_data(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Return reliability-diagram points and ECE for one probability set."""

    ece, bins = expected_calibration_error(
        y_true,
        probabilities,
        n_bins=n_bins,
    )

    non_empty = [item for item in bins if item["count"] > 0]

    return {
        "ece": float(ece),
        "bins": bins,
        "mean_predicted": [item["mean_predicted"] for item in non_empty],
        "fraction_positive": [item["fraction_positive"] for item in non_empty],
        "count": [item["count"] for item in non_empty],
        "lower": [item["lower"] for item in non_empty],
        "upper": [item["upper"] for item in non_empty],
    }


# ---------------------------------------------------------------------------
# Full evaluation bundle
# ---------------------------------------------------------------------------


def calculate_classification_metrics(
    y_true: Any,
    probabilities: Any,
    threshold: float = 0.5,
    *,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Calculate ranking, classification, and probability-quality metrics.

    Args:
        y_true: Binary labels (0 = no default, 1 = default).
        probabilities: Predicted default probabilities in ``[0, 1]``.
        threshold: Decision threshold for classification metrics.
        n_bins: Number of equal-width bins for ECE and reliability curves.

    Returns:
        A JSON-serializable dictionary with ``ranking``, ``classification``,
        ``probability``, ``confusion_matrix``, ``classification_report``, and
        ``curves`` sections.
    """

    y = np.asarray(y_true, dtype=int).ravel()
    p = np.asarray(probabilities, dtype=float).ravel()

    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and probabilities must have the same length.")
    if y.shape[0] == 0:
        raise ValueError("At least one sample is required.")
    if not np.isfinite(p).all():
        raise ValueError("probabilities must be finite.")
    if (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("probabilities must be in [0, 1].")

    classification = classification_metrics_at_threshold(y, p, threshold)

    roc_data = roc_curve_data(y, p)
    pr_data = precision_recall_curve_data(y, p)
    calibration_data = calibration_curve_data(y, p, n_bins=n_bins)
    intercept_slope = calibration_intercept_slope(y, p)

    y_pred = (p >= float(threshold)).astype(int)
    # Explicit labels and zero_division make this well-defined for one-class
    # inputs without suppressing warnings.
    report = classification_report(
        y,
        y_pred,
        labels=[0, 1],
        target_names=["no_default", "default"],
        output_dict=True,
        zero_division=0,
    )

    try:
        log_loss_value = _as_float(log_loss(y, p, labels=[0, 1]))
    except ValueError:
        log_loss_value = None

    try:
        brier_value = _as_float(brier_score_loss(y, p))
    except ValueError:
        brier_value = None

    ranking = {
        "roc_auc": roc_data["roc_auc"],
        "gini": roc_data["gini"],
        "average_precision": pr_data["average_precision"],
        "pr_auc": pr_data["pr_auc"],
    }

    probability = {
        "log_loss": log_loss_value,
        "brier_score": brier_value,
        "expected_calibration_error": calibration_data["ece"],
        "calibration_intercept": intercept_slope["intercept"],
        "calibration_slope": intercept_slope["slope"],
    }

    # A flat metric view is convenient for CSV reports and dashboards.
    flat_metrics: dict[str, Any] = {
        "threshold": float(threshold),
        "n_samples": classification["n_samples"],
        "n_positive": classification["n_positive"],
        "n_negative": classification["n_negative"],
        **ranking,
        **{
            key: classification[key]
            for key in (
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
            )
        },
        **probability,
        "true_negative": classification["true_negative"],
        "false_positive": classification["false_positive"],
        "false_negative": classification["false_negative"],
        "true_positive": classification["true_positive"],
    }

    return {
        "threshold": float(threshold),
        "ranking": ranking,
        "classification": classification,
        "probability": probability,
        "flat_metrics": flat_metrics,
        "confusion_matrix": _binary_confusion(y, y_pred),
        "classification_report": report,
        "curves": {
            "roc": roc_data,
            "precision_recall": pr_data,
            "calibration": calibration_data,
        },
    }


def compact_curves(curves: dict[str, Any]) -> dict[str, Any]:
    """Summarize curves for JSON reports; full points live in CSV files.

    Embedding every ROC/PR point in JSON makes reports multi-megabyte for no
    analytical benefit. The dedicated curve CSVs remain the complete source.
    """

    roc = curves.get("roc", {})
    pr = curves.get("precision_recall", {})
    calibration = curves.get("calibration", {})

    return {
        "roc": {
            "roc_auc": roc.get("roc_auc"),
            "gini": roc.get("gini"),
            "n_points": len(roc.get("fpr", [])),
        },
        "precision_recall": {
            "average_precision": pr.get("average_precision"),
            "pr_auc": pr.get("pr_auc"),
            "n_points": len(pr.get("precision", [])),
        },
        "calibration": {
            "ece": calibration.get("ece"),
            "bins": calibration.get("bins", []),
        },
    }


def metrics_to_rows(metrics: dict[str, Any], group: str) -> list[dict[str, Any]]:
    """Convert a nested metrics dictionary into long-form rows for CSV output."""

    rows: list[dict[str, Any]] = []

    for section in ("ranking", "classification", "probability"):
        for name, value in metrics.get(section, {}).items():
            if isinstance(value, (int, float)) or value is None:
                rows.append(
                    {
                        "group": group,
                        "section": section,
                        "metric": name,
                        "value": value,
                    }
                )

    return rows
