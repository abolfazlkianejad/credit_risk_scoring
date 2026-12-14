"""Final evaluation of the calibrated credit-risk model.

The final test split is used **only** for reporting.  Model selection,
probability-calibration fitting, and threshold selection happen on training
data (out-of-fold predictions) in ``calibrate_model.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.config_loader import load_config
from src.evaluation.metrics import (
    calculate_classification_metrics,
    compact_curves,
    metrics_to_rows,
)
from src.evaluation.thresholds import (
    LEGACY_FALLBACK_THRESHOLD,
    load_selected_threshold,
)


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

    Kept as a small compatibility helper; the authoritative implementation is
    :func:`src.evaluation.metrics.calculate_classification_metrics`.
    """

    metrics = calculate_classification_metrics(
        y_true=pd.Series(y_true).to_numpy(),
        probabilities=pd.Series(probabilities).to_numpy(),
        threshold=threshold,
    )

    flat = metrics["flat_metrics"]

    return {
        "decision_threshold": float(threshold),
        "accuracy": flat["accuracy"],
        "precision": flat["precision"],
        "recall": flat["recall"],
        "f1": flat["f1"],
        "roc_auc": flat["roc_auc"],
        "gini_coefficient": flat["gini"],
        "pr_auc": flat["pr_auc"],
        "confusion_matrix": metrics["confusion_matrix"],
        "classification_report": metrics["classification_report"],
        "probability": metrics["probability"],
        "classification": metrics["classification"],
        "ranking": metrics["ranking"],
        "curves": metrics["curves"],
    }


def _load_calibrator(config: Any, bundle: dict[str, Any] | None) -> Any | None:
    """Load the packaged calibrator, falling back to the standalone artifact."""

    if bundle is not None and bundle.get("calibrator") is not None:
        return bundle["calibrator"]

    calibrator_path = Path(config.paths.models_dir) / "probability_calibrator.joblib"

    if calibrator_path.is_file():
        return joblib.load(calibrator_path)

    return None


def _load_threshold(config: Any, bundle: dict[str, Any] | None) -> tuple[float, str]:
    """Load the decision threshold from the bundle or the canonical report.

    The packaged bundle is authoritative at evaluation time because it is what
    inference actually uses.  The canonical OOF report is the fallback.
    """

    if bundle is not None and "decision_threshold" in bundle:
        return float(bundle["decision_threshold"]), "model_bundle"

    threshold, metadata = load_selected_threshold(config.paths.metrics_dir)
    source = str(metadata.get("source", "legacy_fallback"))

    if threshold == LEGACY_FALLBACK_THRESHOLD and source == "legacy_fallback":
        return threshold, "legacy_fallback"

    return threshold, source


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)


def _compact_metrics_payload(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return one metrics object with curves summarized instead of embedded."""

    return {
        **metrics,
        "curves": compact_curves(metrics.get("curves", {})),
    }


def _write_curve_csvs(
    output_dir: Path,
    calibrated: dict[str, Any],
    uncalibrated: dict[str, Any],
) -> None:
    """Persist ROC, PR, calibration, confusion, and class-report CSV files."""

    roc_rows: list[dict[str, Any]] = []
    pr_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []

    for name, metrics in (
        ("uncalibrated", uncalibrated),
        ("calibrated", calibrated),
    ):
        roc = metrics["curves"]["roc"]
        for fpr, tpr, threshold in zip(
            roc["fpr"],
            roc["tpr"],
            roc["thresholds"],
        ):
            roc_rows.append(
                {
                    "model": name,
                    "fpr": fpr,
                    "tpr": tpr,
                    "threshold": threshold,
                }
            )

        pr = metrics["curves"]["precision_recall"]
        for precision, recall, threshold in zip(
            pr["precision"],
            pr["recall"],
            pr["thresholds"],
        ):
            pr_rows.append(
                {
                    "model": name,
                    "precision": precision,
                    "recall": recall,
                    "threshold": threshold,
                }
            )

        for item in metrics["curves"]["calibration"]["bins"]:
            calibration_rows.append(
                {
                    "model": name,
                    **item,
                }
            )

    pd.DataFrame(roc_rows).to_csv(output_dir / "roc_curve.csv", index=False)
    pd.DataFrame(pr_rows).to_csv(output_dir / "pr_curve.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(
        output_dir / "calibration_curve.csv",
        index=False,
    )

    confusion_rows: list[dict[str, Any]] = []
    report_rows: list[dict[str, Any]] = []

    for name, metrics in (
        ("uncalibrated", uncalibrated),
        ("calibrated", calibrated),
    ):
        confusion_rows.append(
            {
                "model": name,
                **metrics["confusion_matrix"],
            }
        )

        for label, values in metrics["classification_report"].items():
            if not isinstance(values, dict):
                continue
            report_rows.append(
                {
                    "model": name,
                    "class": label,
                    **{
                        key: values.get(key)
                        for key in ("precision", "recall", "f1-score", "support")
                    },
                }
            )

    pd.DataFrame(confusion_rows).to_csv(
        output_dir / "confusion_matrix.csv",
        index=False,
    )
    pd.DataFrame(report_rows).to_csv(
        output_dir / "classification_report.csv",
        index=False,
    )


def main() -> None:
    """Run final evaluation and persist the results."""

    config = load_config()

    print("=" * 72)
    print("FINAL CALIBRATED CREDIT RISK MODEL EVALUATION")
    print("=" * 72)

    # Load test data for final evaluation only.
    X_test, y_test = load_test_data()

    print(f"Test samples: {len(X_test)}")
    print(f"Test features: {X_test.shape[1]}")

    bundle_path = Path(config.paths.models_dir) / "credit_risk_model_bundle.joblib"
    bundle: dict[str, Any] | None = None
    model_path = (
        Path(config.paths.models_dir)
        / "logistic_regression_baseline.joblib"
    )

    if bundle_path.is_file():
        bundle = joblib.load(bundle_path)
        model = bundle["model"]
        print(f"Using packaged model bundle: {bundle_path.name}")
    else:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )
        model = joblib.load(model_path)
        print(f"Using standalone model artifact: {model_path.name}")

    calibrator = _load_calibrator(config, bundle)
    threshold, threshold_source = _load_threshold(config, bundle)

    if model.n_features_in_ != X_test.shape[1]:
        raise ValueError(
            "Model and test feature dimensions do not match. "
            f"Model expects {model.n_features_in_}, "
            f"but test data contains {X_test.shape[1]}."
        )

    raw_probabilities = model.predict_proba(X_test)[:, 1]
    calibrated_probabilities = (
        calibrator.transform(raw_probabilities)
        if calibrator is not None
        else raw_probabilities
    )

    uncalibrated_metrics = calculate_classification_metrics(
        y_test,
        raw_probabilities,
        threshold=threshold,
    )
    calibrated_metrics = calculate_classification_metrics(
        y_test,
        calibrated_probabilities,
        threshold=threshold,
    )

    reference_threshold = 0.5
    uncalibrated_reference = calculate_classification_metrics(
        y_test,
        raw_probabilities,
        threshold=reference_threshold,
    )
    calibrated_reference = calculate_classification_metrics(
        y_test,
        calibrated_probabilities,
        threshold=reference_threshold,
    )

    flat = calibrated_metrics["flat_metrics"]

    # Backward-compatible top-level metrics (calibrated at selected threshold).
    report: dict[str, Any] = {
        "metadata": {
            "dataset": "final_test_split",
            "n_samples": int(len(y_test)),
            "n_positive": int((y_test == 1).sum()),
            "n_negative": int((y_test == 0).sum()),
            "default_rate": float(y_test.mean()),
            "model_type": type(model).__name__,
            "probability_calibrated": calibrator is not None,
            "calibration": (
                calibrator.metadata()
                if calibrator is not None and hasattr(calibrator, "metadata")
                else {"method": "none", "fitted": False}
            ),
            "decision_threshold": float(threshold),
            "threshold_source": threshold_source,
            "reference_threshold": reference_threshold,
            "notes": [
                "The final test split was used for evaluation only.",
                "Calibration and threshold selection used training OOF data.",
                "A monotonic Platt calibrator should not change ROC-AUC or AP.",
            ],
        },
        # Backward-compatible flat summary (calibrated @ selected threshold).
        "decision_threshold": float(threshold),
        "accuracy": flat["accuracy"],
        "precision": flat["precision"],
        "recall": flat["recall"],
        "f1": flat["f1"],
        "roc_auc": flat["roc_auc"],
        "gini_coefficient": flat["gini"],
        "pr_auc": flat["pr_auc"],
        "confusion_matrix": calibrated_metrics["confusion_matrix"],
        "classification_report": calibrated_metrics["classification_report"],
        # Compact summaries only; full curve points are written to CSV.
        "curves": compact_curves(calibrated_metrics["curves"]),
        "calibrated": {
            "at_selected_threshold": _compact_metrics_payload(calibrated_metrics),
            "at_reference_threshold": _compact_metrics_payload(calibrated_reference),
        },
        "uncalibrated": {
            "at_selected_threshold": _compact_metrics_payload(uncalibrated_metrics),
            "at_reference_threshold": _compact_metrics_payload(uncalibrated_reference),
        },
    }

    output_dir = Path(config.paths.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _write_json(output_dir / "final_model_evaluation.json", report)

    metric_rows: list[dict[str, Any]] = []
    metric_rows.extend(
        metrics_to_rows(uncalibrated_metrics, "uncalibrated_selected_threshold")
    )
    metric_rows.extend(
        metrics_to_rows(calibrated_metrics, "calibrated_selected_threshold")
    )
    metric_rows.extend(
        metrics_to_rows(
            uncalibrated_reference,
            "uncalibrated_reference_threshold",
        )
    )
    metric_rows.extend(
        metrics_to_rows(
            calibrated_reference,
            "calibrated_reference_threshold",
        )
    )

    pd.DataFrame(metric_rows).to_csv(
        output_dir / "final_metrics.csv",
        index=False,
    )

    _write_curve_csvs(output_dir, calibrated_metrics, uncalibrated_metrics)

    print("\nFINAL METRICS AT SELECTED THRESHOLD")
    print("-" * 72)
    print(f"{'Metric':<32}{'Uncalibrated':>18}{'Calibrated':>18}")
    for metric_name in (
        "roc_auc",
        "gini",
        "average_precision",
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "matthews_corrcoef",
        "cohens_kappa",
        "log_loss",
        "brier_score",
        "expected_calibration_error",
    ):
        raw_value = uncalibrated_metrics["flat_metrics"].get(metric_name)
        calibrated_value = calibrated_metrics["flat_metrics"].get(metric_name)
        print(
            f"{metric_name:<32}"
            f"{_format(raw_value):>18}"
            f"{_format(calibrated_value):>18}"
        )

    print("\nCONFUSION MATRIX (CALIBRATED @ SELECTED THRESHOLD)")
    print("-" * 72)
    for key, value in calibrated_metrics["confusion_matrix"].items():
        print(f"{key:<25}: {value}")

    print("\n" + "=" * 72)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 72)
    print(f"Report saved to: {output_dir / 'final_model_evaluation.json'}")
    print(f"Flat metrics saved to: {output_dir / 'final_metrics.csv'}")
    print(f"Curve CSVs saved to: {output_dir}")


def _format(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


if __name__ == "__main__":
    main()
