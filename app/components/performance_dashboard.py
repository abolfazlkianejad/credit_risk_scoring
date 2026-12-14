"""Offline Model Performance Dashboard.

All reports are read from ``reports/metrics``.  FastAPI is not contacted and no
model inference is performed.  Tables are rendered as GitHub-flavored Markdown
and charts are rendered with Plotly; no PyArrow dependency is required.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"

CLASSIFICATION_METRICS: tuple[str, ...] = (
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

RANKING_METRICS: tuple[str, ...] = (
    "roc_auc",
    "gini",
    "average_precision",
    "pr_auc",
)

PROBABILITY_METRICS: tuple[str, ...] = (
    "log_loss",
    "brier_score",
    "expected_calibration_error",
    "calibration_intercept",
    "calibration_slope",
)

PRIMARY_CV_METRICS: tuple[str, ...] = (
    "roc_auc",
    "average_precision",
    "f1",
    "balanced_accuracy",
    "brier_score",
)

METRIC_LABELS: dict[str, str] = {
    "roc_auc": "ROC-AUC",
    "gini": "Gini",
    "average_precision": "Average Precision",
    "pr_auc": "PR-AUC",
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "specificity": "Specificity",
    "f1": "F1",
    "f2": "F2",
    "negative_predictive_value": "Negative Predictive Value",
    "false_positive_rate": "False Positive Rate",
    "false_negative_rate": "False Negative Rate",
    "matthews_corrcoef": "Matthews Correlation Coefficient",
    "cohens_kappa": "Cohen's Kappa",
    "youdens_j": "Youden's J",
    "log_loss": "Log Loss",
    "brier_score": "Brier Score",
    "expected_calibration_error": "Expected Calibration Error (ECE)",
    "calibration_intercept": "Calibration Intercept",
    "calibration_slope": "Calibration Slope",
}

HIGHER_IS_BETTER = {
    "accuracy": True,
    "balanced_accuracy": True,
    "precision": True,
    "recall": True,
    "specificity": True,
    "f1": True,
    "f2": True,
    "roc_auc": True,
    "gini": True,
    "average_precision": True,
    "pr_auc": True,
    "negative_predictive_value": True,
    "youdens_j": True,
    "matthews_corrcoef": True,
    "cohens_kappa": True,
    "log_loss": False,
    "brier_score": False,
    "expected_calibration_error": False,
    "false_positive_rate": False,
    "false_negative_rate": False,
}


def read_json(filename: str) -> dict[str, Any]:
    """Read one JSON report from disk, returning an empty dict when absent."""

    path = METRICS_DIR / filename

    if not path.is_file():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        payload = json.load(file)

    return payload if isinstance(payload, dict) else {}


def read_csv(filename: str) -> list[dict[str, str]]:
    """Read one CSV report from disk, returning an empty list when absent."""

    path = METRICS_DIR / filename

    if not path.is_file():
        return []

    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [dict(row) for row in reader]


def _number(value: Any) -> float | None:
    if value is None or value == "" or value == "n/a":
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if result != result or result in (float("inf"), float("-inf")):
        return None
    return result


def _int(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _format(value: Any, *, digits: int = 4) -> str:
    if value is None or value == "":
        return "n/a"
    numeric = _number(value)
    if numeric is None:
        return str(value)
    return f"{numeric:.{digits}f}"


def _label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric.replace("_", " ").title())


def _markdown_escape(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_table(rows: list[dict[str, Any]], columns: list[str] | None = None) -> None:
    """Render a table without relying on pandas' Arrow conversion."""

    if not rows:
        st.info("No table data available.")
        return

    if columns is None:
        columns = list(rows[0].keys())

    header = "| " + " | ".join(_markdown_escape(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| "
        + " | ".join(_markdown_escape(row.get(column)) for column in columns)
        + " |"
        for row in rows
    ]

    st.markdown("\n".join([header, separator, *body]))


def _format_rows(
    rows: Iterable[dict[str, Any]],
    numeric_columns: Iterable[str],
    *,
    digits: int = 4,
) -> list[dict[str, Any]]:
    numeric = set(numeric_columns)
    formatted: list[dict[str, Any]] = []

    for row in rows:
        output = dict(row)
        for column in numeric:
            if column in output:
                output[column] = _format(output[column], digits=digits)
        formatted.append(output)

    return formatted


def _flat(metrics: dict[str, Any]) -> dict[str, Any]:
    return metrics.get("flat_metrics", {})


def _calibrated_metrics(final_report: dict[str, Any]) -> dict[str, Any]:
    calibrated = final_report.get("calibrated", {})
    if isinstance(calibrated, dict):
        selected = calibrated.get("at_selected_threshold")
        if isinstance(selected, dict):
            return selected
    return {}


def _uncalibrated_metrics(final_report: dict[str, Any]) -> dict[str, Any]:
    uncalibrated = final_report.get("uncalibrated", {})
    if isinstance(uncalibrated, dict):
        selected = uncalibrated.get("at_selected_threshold")
        if isinstance(selected, dict):
            return selected
    return {}


def _threshold(final_report: dict[str, Any]) -> float | None:
    value = (
        final_report.get("decision_threshold")
        or final_report.get("metadata", {}).get("decision_threshold")
    )
    numeric = _number(value)
    return numeric


def _improvement_direction(metric: str, raw: Any, calibrated: Any) -> str:
    raw_number = _number(raw)
    calibrated_number = _number(calibrated)

    if raw_number is None or calibrated_number is None:
        return "n/a"

    higher_is_better = HIGHER_IS_BETTER.get(metric)
    if higher_is_better is None:
        return "n/a"

    delta = calibrated_number - raw_number
    if abs(delta) < 1e-12:
        return "No change"
    if higher_is_better:
        return "Improved" if delta > 0 else "Worsened"
    return "Improved" if delta < 0 else "Worsened"


def _render_missing_reports(metric_count: int) -> None:
    if metric_count:
        return
    st.warning(
        "No model performance reports were found in `reports/metrics`. "
        "Run calibration, packaging, final evaluation, and model comparison.",
        icon=":material/folder_off:",
    )
    st.code(
        ".\\.venv\\Scripts\\python.exe -m src.models.calibrate_model\n"
        ".\\.venv\\Scripts\\python.exe -m src.models.package_model\n"
        ".\\.venv\\Scripts\\python.exe -m src.models.evaluate_final_model\n"
        ".\\.venv\\Scripts\\python.exe -m src.models.compare_models",
        language="powershell",
    )


def _render_main_cards(calibrated_flat: dict[str, Any]) -> None:
    main_metrics = (
        ("ROC-AUC", "roc_auc"),
        ("Average Precision", "average_precision"),
        ("F1", "f1"),
        ("Balanced Accuracy", "balanced_accuracy"),
        ("Brier Score", "brier_score"),
    )

    columns = st.columns(5)

    for column, (title, metric_name) in zip(columns, main_metrics):
        with column:
            st.metric(
                title,
                _format(calibrated_flat.get(metric_name)),
                help=_label(metric_name),
            )


def _render_metric_comparison(
    metric_names: tuple[str, ...],
    raw_flat: dict[str, Any],
    calibrated_flat: dict[str, Any],
) -> None:
    rows: list[dict[str, Any]] = []

    for metric in metric_names:
        raw_value = raw_flat.get(metric)
        calibrated_value = calibrated_flat.get(metric)
        raw_number = _number(raw_value)
        calibrated_number = _number(calibrated_value)
        delta = (
            calibrated_number - raw_number
            if raw_number is not None and calibrated_number is not None
            else None
        )

        rows.append(
            {
                "Metric": _label(metric),
                "Uncalibrated": _format(raw_value),
                "Calibrated": _format(calibrated_value),
                "Change": _format(delta),
                "Assessment": _improvement_direction(metric, raw_value, calibrated_value),
            }
        )

    render_table(rows)


def _render_confusion_matrix(calibrated: dict[str, Any]) -> None:
    matrix = calibrated.get("confusion_matrix", {})

    if isinstance(matrix, dict):
        tn = _int(matrix.get("true_negative")) or 0
        fp = _int(matrix.get("false_positive")) or 0
        fn = _int(matrix.get("false_negative")) or 0
        tp = _int(matrix.get("true_positive")) or 0
    elif isinstance(matrix, list) and len(matrix) == 2:
        tn = int(matrix[0][0])
        fp = int(matrix[0][1])
        fn = int(matrix[1][0])
        tp = int(matrix[1][1])
    else:
        st.info("Confusion matrix not available.")
        return

    z = [[tn, fp], [fn, tp]]
    labels = ["No Default", "Default"]

    text = [[str(value) for value in row] for row in z]

    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted No Default", "Predicted Default"],
            y=["Actual No Default", "Actual Default"],
            colorscale="Blues",
            showscale=True,
            text=text,
            texttemplate="%{text}",
            hovertemplate="%{y}<br>%{x}<br>Count=%{z}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Confusion Matrix (Calibrated @ Selected Threshold)",
        height=420,
        margin={"l": 110, "r": 30, "t": 64, "b": 80},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figure, width="stretch", key="performance_confusion_matrix")

    render_table(
        [
            {"Cell": "True Negative (TN)", "Count": tn, "Meaning": "Correctly accepted / no-default"},
            {"Cell": "False Positive (FP)", "Count": fp, "Meaning": "Incorrectly flagged as default"},
            {"Cell": "False Negative (FN)", "Count": fn, "Meaning": "Missed defaults"},
            {"Cell": "True Positive (TP)", "Count": tp, "Meaning": "Correctly identified defaults"},
        ]
    )
    _ = labels  # kept for readability; axis labels above are explicit.


def _render_roc_curve(calibrated_flat: dict[str, Any], roc_rows: list[dict[str, str]]) -> None:
    figure = go.Figure()

    for model, name in (("uncalibrated", "Uncalibrated"), ("calibrated", "Calibrated")):
        rows = [row for row in roc_rows if row.get("model") == model]
        rows.sort(key=lambda row: _number(row.get("fpr")) or 0.0)

        if not rows:
            continue

        figure.add_trace(
            go.Scatter(
                x=[_number(row.get("fpr")) for row in rows],
                y=[_number(row.get("tpr")) for row in rows],
                mode="lines",
                name=name,
                hovertemplate="FPR=%{x:.4f}<br>TPR=%{y:.4f}<extra></extra>",
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random",
            line={"dash": "dash", "color": "#94A3B8"},
            hoverinfo="skip",
        )
    )
    figure.update_layout(
        title=(
            "ROC Curve"
            + (
                f" آ· ROC-AUC={calibrated_flat.get('roc_auc'):.4f}"
                if isinstance(calibrated_flat.get("roc_auc"), (int, float))
                else ""
            )
        ),
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=460,
        margin={"l": 50, "r": 30, "t": 64, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        yaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(figure, width="stretch", key="performance_roc_curve")


def _render_precision_recall_curve(
    calibrated_flat: dict[str, Any],
    pr_rows: list[dict[str, str]],
    final_report: dict[str, Any],
) -> None:
    figure = go.Figure()

    for model, name in (("uncalibrated", "Uncalibrated"), ("calibrated", "Calibrated")):
        rows = [row for row in pr_rows if row.get("model") == model]
        rows.sort(key=lambda row: _number(row.get("recall")) or 0.0)

        if not rows:
            continue

        figure.add_trace(
            go.Scatter(
                x=[_number(row.get("recall")) for row in rows],
                y=[_number(row.get("precision")) for row in rows],
                mode="lines",
                name=name,
                hovertemplate="Recall=%{x:.4f}<br>Precision=%{y:.4f}<extra></extra>",
            )
        )

    metadata = final_report.get("metadata", {})
    baseline = _number(metadata.get("default_rate"))
    if baseline is not None:
        figure.add_hline(
            y=baseline,
            line_dash="dash",
            line_color="#94A3B8",
            annotation_text=f"Prevalence={baseline:.3f}",
        )

    average_precision = _number(calibrated_flat.get("average_precision"))
    title_suffix = f" آ· AP={average_precision:.4f}" if average_precision is not None else ""

    figure.update_layout(
        title=f"Precision-Recall Curve{title_suffix}",
        xaxis_title="Recall",
        yaxis_title="Precision",
        height=460,
        margin={"l": 50, "r": 30, "t": 64, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        yaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(figure, width="stretch", key="performance_pr_curve")


def _render_calibration_curve(
    calibrated_flat: dict[str, Any],
    calibration_rows: list[dict[str, str]],
) -> None:
    figure = go.Figure()

    for model, name in (("uncalibrated", "Uncalibrated"), ("calibrated", "Calibrated")):
        rows = [
            row
            for row in calibration_rows
            if row.get("model") == model
            and (_int(row.get("count")) or 0) > 0
            and _number(row.get("mean_predicted")) is not None
            and _number(row.get("fraction_positive")) is not None
        ]
        rows.sort(key=lambda row: _number(row.get("mean_predicted")) or 0.0)

        if not rows:
            continue

        counts = [_int(row.get("count")) or 0 for row in rows]
        max_count = max(counts) if counts else 1

        figure.add_trace(
            go.Scatter(
                x=[_number(row.get("mean_predicted")) for row in rows],
                y=[_number(row.get("fraction_positive")) for row in rows],
                mode="lines+markers",
                name=name,
                marker={
                    "size": [8 + 18 * count / max_count for count in counts],
                    "opacity": 0.78,
                },
                customdata=counts,
                hovertemplate=(
                    "Mean predicted=%{x:.4f}<br>"
                    "Fraction positive=%{y:.4f}<br>"
                    "Count=%{customdata}<extra></extra>"
                ),
            )
        )

    figure.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Perfect calibration",
            line={"dash": "dash", "color": "#94A3B8"},
            hoverinfo="skip",
        )
    )

    ece = _number(calibrated_flat.get("expected_calibration_error"))
    title_suffix = f" آ· ECE={ece:.4f}" if ece is not None else ""

    figure.update_layout(
        title=f"Calibration Curve (Reliability Diagram){title_suffix}",
        xaxis_title="Mean Predicted Probability",
        yaxis_title="Observed Fraction Positive",
        height=460,
        margin={"l": 50, "r": 30, "t": 64, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        yaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(figure, width="stretch", key="performance_calibration_curve")


def _render_threshold_analysis(threshold_rows: list[dict[str, str]], selected_threshold: float | None) -> None:
    if not threshold_rows:
        st.info("Threshold analysis report not available. Run `calibrate_model`.")
        return

    thresholds = [_number(row.get("threshold")) for row in threshold_rows]

    quality_metrics = (
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1", "F1"),
        ("f2", "F2"),
        ("specificity", "Specificity"),
        ("balanced_accuracy", "Balanced Accuracy"),
    )

    figure = go.Figure()

    for metric, name in quality_metrics:
        figure.add_trace(
            go.Scatter(
                x=thresholds,
                y=[_number(row.get(metric)) for row in threshold_rows],
                mode="lines+markers",
                name=name,
                hovertemplate=f"{name} at threshold=%{{x:.2f}}: %{{y:.4f}}<extra></extra>",
            )
        )

    if selected_threshold is not None:
        figure.add_vline(
            x=selected_threshold,
            line_dash="dash",
            line_color="#B91C1C",
            annotation_text=f"Selected {selected_threshold:.2f}",
            annotation_position="top",
        )

    figure.update_layout(
        title="Decision Threshold Analysis (Training OOF, F1-Selected)",
        xaxis_title="Decision Threshold",
        yaxis_title="Score",
        height=480,
        margin={"l": 50, "r": 30, "t": 64, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": "#E2E8F0", "dtick": 0.1},
        yaxis={"range": [0, 1], "gridcolor": "#E2E8F0"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(figure, width="stretch", key="performance_threshold_analysis")

    error_figure = go.Figure()
    for metric, name in (
        ("false_positive", "False Positives"),
        ("false_negative", "False Negatives"),
    ):
        error_figure.add_trace(
            go.Scatter(
                x=thresholds,
                y=[_number(row.get(metric)) for row in threshold_rows],
                mode="lines+markers",
                name=name,
                hovertemplate=f"{name} at threshold=%{{x:.2f}}: %{{y}}<extra></extra>",
            )
        )

    if selected_threshold is not None:
        error_figure.add_vline(
            x=selected_threshold,
            line_dash="dash",
            line_color="#0F172A",
            annotation_text="Selected",
        )

    error_figure.update_layout(
        title="False-Positive vs. False-Negative Trade-off",
        xaxis_title="Decision Threshold",
        yaxis_title="Number of Applicants (Training OOF)",
        height=430,
        margin={"l": 50, "r": 30, "t": 64, "b": 50},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": "#E2E8F0", "dtick": 0.1},
        yaxis={"gridcolor": "#E2E8F0"},
        legend={"orientation": "h", "y": -0.2},
    )
    st.plotly_chart(error_figure, width="stretch", key="performance_fp_fn_tradeoff")

    st.info(
        "**Threshold logic.** Lowering the threshold flags more applicants, "
        "usually increasing recall but also false positives (FPR rises, "
        "specificity falls); raising it reduces false positives but misses "
        "more defaults (false negatives increase, recall falls). Precision "
        "and recall move in opposing directions over much of the sweep. The "
        "saved threshold maximizes F1 on calibrated training OOF predictions, "
        "not test performance, realized losses, or fairness constraints. "
        "FP = risky reject/review trade-offs for creditworthy applicants; "
        "FN = missed defaults can create credit losses. Real policy should "
        "set explicit false-positive vs. false-negative costs.",
        icon=":material/balance:",
    )

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "f2",
        "specificity",
        "balanced_accuracy",
        "false_positive_rate",
        "false_negative_rate",
        "false_positive",
        "false_negative",
    ]
    available = [column for column in display_columns if column in threshold_rows[0]]

    render_table(
        _format_rows(
            threshold_rows,
            [column for column in available if column != "threshold"],
            digits=4,
        ),
        columns=available,
    )


def _render_cv_comparison(cv_rows: list[dict[str, str]]) -> None:
    if not cv_rows:
        st.info("Cross-validation report not available. Run `compare_models`.")
        return

    numeric = ("Mean", "Std")
    model_names = sorted({row.get("Model", "") for row in cv_rows if row.get("Model")})

    primary_tables: list[dict[str, Any]] = []

    for model in model_names:
        output: dict[str, Any] = {"Model": model}
        for metric in PRIMARY_CV_METRICS:
            match = next(
                (
                    row
                    for row in cv_rows
                    if row.get("Model") == model and row.get("Metric") == metric
                ),
                None,
            )
            if match:
                output[f"{_label(metric)} Mean"] = _format(match.get("Mean"))
                output[f"{_label(metric)} Std"] = _format(match.get("Std"))
            else:
                output[f"{_label(metric)} Mean"] = "n/a"
                output[f"{_label(metric)} Std"] = "n/a"
        primary_tables.append(output)

    render_table(primary_tables)

    available_metrics = sorted(
        {
            row.get("Metric", "")
            for row in cv_rows
            if row.get("Metric") in CLASSIFICATION_METRICS + RANKING_METRICS + PROBABILITY_METRICS + PRIMARY_CV_METRICS
        }
    )

    metric_to_plot = st.selectbox(
        "Cross-validation metric",
        options=available_metrics or list(PRIMARY_CV_METRICS),
        index=(
            available_metrics.index("roc_auc")
            if "roc_auc" in available_metrics
            else 0
        ),
        format_func=_label,
        key="performance_cv_metric",
    )

    selected_rows = [
        row for row in cv_rows if row.get("Metric") == metric_to_plot
    ]
    selected_rows.sort(key=lambda row: _number(row.get("Mean")) or float("-inf"), reverse=True)

    if selected_rows:
        figure = go.Figure(
            go.Bar(
                x=[row.get("Model", "") for row in selected_rows],
                y=[_number(row.get("Mean")) for row in selected_rows],
                error_y={
                    "type": "data",
                    "array": [_number(row.get("Std")) or 0.0 for row in selected_rows],
                },
                marker_color="#1D4ED8",
                hovertemplate="%{x}<br>Mean=%{y:.4f}<br>Std=%{error_y.array:.4f}<extra></extra>",
            )
        )
        figure.update_layout(
            title=f"{_label(metric_to_plot)} آ· Mean آ± Std Across Folds",
            xaxis_title="Model",
            yaxis_title=_label(metric_to_plot),
            height=450,
            margin={"l": 50, "r": 30, "t": 64, "b": 100},
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_tickangle=-25,
        )
        st.plotly_chart(figure, width="stretch", key="performance_cv_chart")

    with st.expander("Complete cross-validation results", expanded=False):
        render_table(_format_rows(cv_rows, numeric), columns=["Model", "Metric", "Mean", "Std", "Valid Folds"])


def _render_per_class_report(class_report_rows: list[dict[str, str]], final_report: dict[str, Any]) -> None:
    if class_report_rows:
        per_class = [
            row
            for row in class_report_rows
            if row.get("model") == "calibrated"
            and row.get("class") in {"no_default", "default"}
        ]
        if per_class:
            rows = [
                {
                    "Class": row.get("class"),
                    "Precision": _format(row.get("precision")),
                    "Recall": _format(row.get("recall")),
                    "F1": _format(row.get("f1-score")),
                    "Support": row.get("support"),
                }
                for row in per_class
            ]
            render_table(rows)
            return

    report = final_report.get("classification_report", {})
    rows = []
    for label, values in report.items():
        if isinstance(values, dict) and label in {"no_default", "default", "0", "1"}:
            rows.append(
                {
                    "Class": label,
                    "Precision": _format(values.get("precision")),
                    "Recall": _format(values.get("recall")),
                    "F1": _format(values.get("f1-score")),
                    "Support": values.get("support"),
                }
            )
    render_table(rows)


def render_performance_dashboard() -> None:
    """Render the complete offline model-performance page."""

    st.markdown(
        """
        <div class="hero">
            <div class="hero-top">
                <div>
                    <h1 class="hero-title">Model Performance Dashboard</h1>
                    <p class="hero-subtitle">
                        Calibration, discrimination, error, threshold,
                        cross-validation, and per-class diagnostics آ·
                        loaded from reports on disk آ· FastAPI not required
                    </p>
                </div>
                <div class="status-pill warning">SYNTHETIC DATA</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "**Synthetic-data limitation.** This project trains and evaluates on a "
        "synthetic / demonstration dataset, not verified real-world banking "
        "customers. Results illustrate engineering quality and evaluation "
        "methodology; they do not demonstrate real-world lending performance, "
        "profitability, fairness, regulatory compliance, or external validity.",
        icon=":material/warning:",
    )

    final_report = read_json("final_model_evaluation.json")
    calibration_training = read_json("calibration_training.json")
    selected_threshold_report = read_json("selected_threshold.json")
    threshold_report = read_json("threshold_analysis.json")

    calibrated = _calibrated_metrics(final_report)
    uncalibrated = _uncalibrated_metrics(final_report)
    calibrated_flat = _flat(calibrated)
    raw_flat = _flat(uncalibrated)

    roc_rows = read_csv("roc_curve.csv")
    pr_rows = read_csv("pr_curve.csv")
    calibration_rows = read_csv("calibration_curve.csv")
    threshold_rows = read_csv("threshold_comparison.csv")
    cv_rows = read_csv("cross_validation_results.csv")
    class_report_rows = read_csv("classification_report.csv")

    available_count = sum(
        bool(item)
        for item in (
            final_report,
            calibration_training,
            selected_threshold_report,
            threshold_report,
            roc_rows,
            pr_rows,
            calibration_rows,
            threshold_rows,
            cv_rows,
            class_report_rows,
        )
    )
    _render_missing_reports(available_count)

    if final_report:
        metadata = final_report.get("metadata", {})
        st.caption(
            "Evaluation data: "
            + str(metadata.get("dataset", "final_test_split"))
            + " آ· samples="
            + str(metadata.get("n_samples", final_report.get("n_samples", "n/a")))
            + " آ· calibration="
            + (
                "Platt scaling"
                if metadata.get("probability_calibrated")
                else "none"
            )
            + " آ· test set not used for selection"
        )

    st.subheader("Main Model Metrics")
    _render_main_cards(calibrated_flat or final_report)

    threshold = _threshold(final_report)
    st.caption(
        f"Selected decision threshold: {threshold:.4f}" if threshold is not None else "Selected decision threshold: n/a"
    )

    st.subheader("Calibration: Before vs. After")
    st.markdown(
        "Platt scaling is fitted on stratified-CV OOF **training** probabilities "
        "only. Final test results below are evaluation only. A monotonic "
        "calibrator should not change ROC-AUC or Average Precision; improvement "
        "claims below refer to actual observed changes, especially Log Loss, "
        "Brier Score, ECE, calibration intercept/slope, while classification "
        "metrics can change when probability scale shifts."
    )
    _render_metric_comparison(RANKING_METRICS, raw_flat, calibrated_flat)

    st.subheader("Probability Quality")
    _render_metric_comparison(PROBABILITY_METRICS, raw_flat, calibrated_flat)

    st.subheader("Complete Classification Metrics")
    classification_rows = [
        {
            "Metric": _label(metric),
            "Uncalibrated": _format(raw_flat.get(metric)),
            "Calibrated": _format(calibrated_flat.get(metric)),
        }
        for metric in CLASSIFICATION_METRICS
    ]
    render_table(classification_rows)

    # Full probability + ranking flat table for transparency.
    with st.expander("Complete ranking + probability metrics (CSV-ready values)", expanded=False):
        render_table(
            [
                {"Metric": key, "Value": _format(value)}
                for key, value in sorted(calibrated_flat.items())
                if _number(value) is not None
            ]
        )

    st.subheader("Confusion Matrix")
    _render_confusion_matrix(calibrated)

    st.subheader("ROC Curve + Precision-Recall Curve")
    roc_col, pr_col = st.columns(2)
    with roc_col:
        _render_roc_curve(calibrated_flat, roc_rows)
    with pr_col:
        _render_precision_recall_curve(calibrated_flat, pr_rows, final_report)

    st.subheader("Calibration Curve")
    _render_calibration_curve(calibrated_flat, calibration_rows)

    st.subheader("Decision Threshold Analysis")
    selected = _number(
        selected_threshold_report.get("selected_threshold")
        or threshold_report.get("selected_threshold")
        or threshold
    )
    _render_threshold_analysis(threshold_rows, selected)

    st.subheader("Cross-Validation Model Comparison")
    st.caption(
        "Consistent stratified folds and per-fold preprocessing on training "
        "data only. Scores below show mean آ± standard deviation across folds "
        "at reference threshold 0.50; they are not test-set model selection."
    )
    _render_cv_comparison(cv_rows)

    st.subheader("Per-Class Performance")
    _render_per_class_report(class_report_rows, final_report)

    st.subheader("Model Limitations")
    st.markdown(
        """
        - **Synthetic data:** generated/demo data cannot validate real-world credit outcomes;
          results are portfolio demonstrations, not evidence of banking performance.
        - **Not a lending decision:** outputs are decision support, not certified credit advice,
          automatic approval/rejection, legal compliance, or production underwriting.
        - **Probability vs. policy:** Platt scaling improves reliability only if observed
          calibration metrics improve; it does not create predictive signal or guarantee
          realized ranking/calibration under shift. ROC-AUC / AP need not change under monotonic calibration.
        - **Threshold trade-offs:** F1-selected thresholds do not encode lender-specific
          costs of FP/FN, review capacity, expected loss, profit, or fairness. Real policy
          requires explicit costs, constraints, external validation, and human oversight.
        - **No causal explanation:** contributions or relationships in this dashboard are
          predictive diagnostics, not causal drivers. No fairness, bias, privacy,
          robustness, or regulatory audit is demonstrated.
        - **Distribution shift / drift:** performance can deteriorate when applicant mix,
          policy, economics, or data collection change; monitor and recalibrate/retrain
          with representative validated data.
        - **Scope:** one packaged Logistic Regression production artifact; model-comparison
          winners are not automatically promoted. Additional complexity needs a meaningful,
          stable improvement and independent validation.
        """
    )

    st.divider()
    st.caption(
        "Source reports: `reports/metrics/final_model_evaluation.json`, "
        "`calibration_training.json`, `threshold_comparison.csv`, "
        "`cross_validation_results.csv`, curve CSVs, and classification reports. "
        "No FastAPI connection or PyArrow is required for this page."
    )
