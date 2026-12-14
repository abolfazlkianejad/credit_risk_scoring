"""Decision-threshold sweep, selection, and packaging tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.thresholds import (
    DEFAULT_THRESHOLDS,
    LEGACY_FALLBACK_THRESHOLD,
    evaluate_thresholds,
    load_selected_threshold,
    select_threshold,
)


def test_threshold_grid_is_010_to_090_with_required_metrics() -> None:
    y_true = [0, 1, 0, 1, 1, 0, 1, 0, 1, 0] * 4
    probabilities = [0.05, 0.95, 0.2, 0.8, 0.65, 0.35, 0.55, 0.45, 0.75, 0.15] * 4

    results = evaluate_thresholds(y_true, probabilities)

    assert [round(value, 2) for value in DEFAULT_THRESHOLDS] == [
        round(0.10 + 0.05 * index, 2) for index in range(17)
    ]
    assert len(results) == 17
    assert results[0]["threshold"] == pytest.approx(0.10)
    assert results[-1]["threshold"] == pytest.approx(0.90)

    required = {
        "precision",
        "recall",
        "f1",
        "f2",
        "specificity",
        "balanced_accuracy",
    }
    assert required.issubset(results[0].keys())

    for row in results:
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0
        assert 0.0 <= row["f1"] <= 1.0
        assert 0.0 <= row["f2"] <= 1.0
        assert 0.0 <= row["specificity"] <= 1.0
        assert 0.0 <= row["balanced_accuracy"] <= 1.0


def test_threshold_selection_maximizes_f1_on_supplied_training_oof_only() -> None:
    rows = evaluate_thresholds(
        [0, 1, 0, 1, 1, 0, 1, 0, 1, 0],
        [0.05, 0.95, 0.2, 0.8, 0.65, 0.35, 0.55, 0.45, 0.75, 0.15],
    )

    selected = select_threshold(rows, metric="f1")

    best_f1 = max(row["f1"] for row in rows)
    assert selected["f1"] == pytest.approx(best_f1)
    assert selected["threshold"] in {row["threshold"] for row in rows}
    assert selected["selection_metric"] == "f1"
    assert "OOF" not in selected["selection_rule"].upper()  # rule text need not claim data


def test_threshold_selection_tie_breaking_and_determinism() -> None:
    results = [
        {
            "threshold": 0.4,
            "f1": 0.6,
            "balanced_accuracy": 0.7,
            "precision": 0.6,
            "recall": 0.6,
        },
        {
            "threshold": 0.3,
            "f1": 0.6,
            "balanced_accuracy": 0.7,
            "precision": 0.6,
            "recall": 0.6,
        },
        {
            "threshold": 0.5,
            "f1": 0.6,
            "balanced_accuracy": 0.8,
            "precision": 0.5,
            "recall": 0.7,
        },
    ]

    selected = select_threshold(results, metric="f1")

    assert selected["threshold"] == 0.5
    assert select_threshold(list(reversed(results)), metric="f1")["threshold"] == 0.5


def test_threshold_selection_rejects_empty_or_unknown_metric() -> None:
    with pytest.raises(ValueError, match="At least one"):
        select_threshold([])
    with pytest.raises(ValueError, match="Unknown"):
        select_threshold([{"threshold": 0.5, "f1": 1.0}], metric="not_a_metric")


def test_selected_threshold_is_read_and_validated_for_model_bundle(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()

    threshold_path = metrics_dir / "selected_threshold.json"
    threshold_path.write_text(
        json.dumps(
            {
                "selected_threshold": 0.3,
                "selection_metric": "f1",
                "selection_rule": "maximize f1 on calibrated training OOF",
                "selected_metrics": {"f1": 0.6},
            }
        ),
        encoding="utf-8",
    )

    threshold, metadata = load_selected_threshold(metrics_dir)

    assert threshold == pytest.approx(0.3)
    assert metadata["source"] == "training_oof_calibrated"
    assert metadata["selected_metrics"] == {"f1": 0.6}

    threshold_path.write_text(json.dumps({"selected_threshold": 1.5}), encoding="utf-8")

    with pytest.raises(ValueError, match="threshold"):
        load_selected_threshold(metrics_dir)


def test_missing_selected_threshold_uses_documented_legacy_fallback(tmp_path: Path) -> None:
    threshold, metadata = load_selected_threshold(tmp_path)

    assert threshold == LEGACY_FALLBACK_THRESHOLD
    assert metadata["source"] == "legacy_fallback"
