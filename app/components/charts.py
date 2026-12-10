"""Plotly charts for actual prediction outputs."""

from __future__ import annotations

import plotly.graph_objects as go

BRAND_BLUE = "#1D4ED8"
BRAND_NAVY = "#0F172A"
BRAND_TEAL = "#0F766E"
RISK_RED = "#B91C1C"
SOFT_BLUE = "#DBEAFE"
SOFT_RED = "#FEE2E2"
MUTED = "#64748B"


def _validate_probability(value: float, name: str) -> float:
    """Validate a probability used for display."""

    numeric = float(value)

    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{name} must be in the range [0, 1].")

    return numeric


def format_percentage_comparison(probability: float, threshold: float) -> tuple[str, str]:
    """Format a probability/threshold pair without contradicting raw classification.

    Ordinary values retain two decimal places. Precision increases only when
    rounding would render a probability/threshold pair on the wrong side of the
    actual threshold. Returned classification always uses unrounded probability.
    """

    probability_value = _validate_probability(probability, "default_probability")
    threshold_value = _validate_probability(threshold, "decision_threshold")
    probability_pct = probability_value * 100
    threshold_pct = threshold_value * 100
    high_risk = probability_value >= threshold_value

    for precision in (2, 4, 6, 12):
        probability_text = f"{probability_pct:.{precision}f}"
        threshold_text = f"{threshold_pct:.{precision}f}"
        rendered_probability = float(probability_text)
        rendered_threshold = float(threshold_text)

        if (rendered_probability >= rendered_threshold) == high_risk:
            return probability_text + "%", threshold_text + "%"

    return repr(probability_pct) + "%", repr(threshold_pct) + "%"


def probability_gauge(default_probability: float, decision_threshold: float) -> go.Figure:
    """Create a gauge showing actual probability and decision threshold."""

    probability = _validate_probability(default_probability, "default_probability")
    threshold = _validate_probability(decision_threshold, "decision_threshold")

    probability_pct = probability * 100
    threshold_pct = threshold * 100
    bar_color = RISK_RED if probability >= threshold else BRAND_TEAL

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability_pct,
            number={"suffix": "%", "valueformat": ".4f", "font": {"size": 34}},
            title={"text": "Default Probability", "font": {"size": 16}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": bar_color, "thickness": 0.28},
                "bgcolor": "white",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, threshold_pct], "color": SOFT_BLUE},
                    {"range": [threshold_pct, 100], "color": SOFT_RED},
                ],
                "threshold": {
                    "line": {"color": BRAND_NAVY, "width": 4},
                    "thickness": 0.8,
                    "value": threshold_pct,
                },
            },
        )
    )

    figure.update_layout(
        height=340,
        margin={"l": 28, "r": 28, "t": 56, "b": 24},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": BRAND_NAVY},
    )

    return figure


def probability_vs_threshold(
    default_probability: float,
    decision_threshold: float,
) -> go.Figure:
    """Create a bar comparison of actual probability and threshold."""

    probability = _validate_probability(default_probability, "default_probability")
    threshold = _validate_probability(decision_threshold, "decision_threshold")

    probability_pct = probability * 100
    threshold_pct = threshold * 100
    high_risk = probability >= threshold
    probability_color = RISK_RED if high_risk else BRAND_TEAL
    probability_text, threshold_text = format_percentage_comparison(probability, threshold)

    figure = go.Figure(
        go.Bar(
            x=["Predicted Default", "Decision Threshold"],
            y=[probability_pct, threshold_pct],
            marker_color=[probability_color, BRAND_BLUE],
            text=[probability_text, threshold_text],
            textposition="outside",
            hovertemplate="%{x}: %{y:.4f}%<extra></extra>",
        )
    )

    upper = max(probability_pct, threshold_pct, 1.0)
    figure.update_layout(
        title="Probability vs. Decision Threshold",
        height=340,
        margin={"l": 36, "r": 24, "t": 64, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Segoe UI, sans-serif", "color": BRAND_NAVY},
        yaxis={"title": "Probability (%)", "range": [0, upper * 1.18], "gridcolor": "#E2E8F0"},
        xaxis={"title": ""},
        showlegend=False,
    )

    return figure


def risk_classification_chart(
    default_probability: float,
    decision_threshold: float,
) -> go.Figure:
    """Create a compact visualization of which side of threshold was reached."""

    probability = _validate_probability(default_probability, "default_probability")
    threshold = _validate_probability(decision_threshold, "decision_threshold")

    high_risk = probability >= threshold
    risk_level = "HIGH_RISK" if high_risk else "LOW_RISK"
    probability_pct = probability * 100
    threshold_pct = threshold * 100

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=[probability_pct],
            y=[""],
            orientation="h",
            marker_color=RISK_RED if high_risk else BRAND_TEAL,
            name="Default probability",
            hovertemplate="Default probability: %{x:.4f}%<extra></extra>",
        )
    )
    figure.add_vline(
        x=threshold_pct,
        line_width=3,
        line_dash="dash",
        line_color=BRAND_NAVY,
        annotation_text="Threshold",
        annotation_position="top",
    )
    figure.update_layout(
        title=f"Classification: {risk_level}",
        height=220,
        margin={"l": 24, "r": 24, "t": 64, "b": 32},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"range": [0, 100], "ticksuffix": "%", "title": "Probability"},
        yaxis={"visible": False},
        showlegend=False,
        font={"family": "Inter, Segoe UI, sans-serif", "color": BRAND_NAVY, "size": 12},
    )

    return figure
