"""Prediction result rendering for the Streamlit dashboard."""

from __future__ import annotations

import streamlit as st

from app.components.charts import (
    format_percentage_comparison,
    probability_gauge,
    probability_vs_threshold,
)
from src.api.schemas import PredictionResponse, RiskLevel


def _render_explanation(prediction: PredictionResponse) -> None:
    """Render a simple, non-causal explanation of the classification."""

    probability = prediction.default_probability
    threshold = prediction.decision_threshold
    risk_level = prediction.risk_level.value
    formatted_probability, formatted_threshold = format_percentage_comparison(probability, threshold)

    if prediction.risk_level is RiskLevel.HIGH_RISK:
        relation = (
            f"The predicted probability ({formatted_probability}) is at or above "
            f"the decision threshold ({formatted_threshold})."
        )
    else:
        relation = (
            f"The predicted probability ({formatted_probability}) is below "
            f"the decision threshold ({formatted_threshold})."
        )

    st.markdown("### Prediction Explanation")
    st.markdown(
        f"""
        - **What default probability means:** The model estimates a
          **{formatted_probability}** chance of default for this customer profile.
          This is a risk score, not a guarantee.
        - **What the decision threshold means:** The configured cutoff is
          **{formatted_threshold}**. Scores at or above it are classified as
          `HIGH_RISK`; scores below it are classified as `LOW_RISK`.
        - **Why this customer is `{risk_level}`:** {relation}
        """
    )
    st.caption(
        "These explanations describe the classification rule and output, not "
        "causal drivers. This prototype does not claim causal explanation, "
        "fairness, legal compliance, or suitability for real credit approval. "
        "When packaged, probability calibration is applied; this does not "
        "guarantee real-world accuracy. `LOW_RISK` does not mean zero risk. "
        "The dataset is synthetic."
    )


def render_prediction_result(prediction: PredictionResponse) -> None:
    """Render metrics, Plotly visualizations, and prediction explanation."""

    probability = prediction.default_probability
    threshold = prediction.decision_threshold
    risk_level = prediction.risk_level.value
    high_risk = prediction.risk_level is RiskLevel.HIGH_RISK
    formatted_probability, formatted_threshold = format_percentage_comparison(probability, threshold)

    st.markdown("### Prediction Results")

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.metric(
            "Default Probability",
            formatted_probability,
            help="Estimated probability of default returned by the model.",
        )

    with metric_col2:
        st.metric(
            "Risk Classification",
            risk_level,
            help="HIGH_RISK when probability is at or above the threshold.",
        )
        badge_class = "risk-badge-high" if high_risk else "risk-badge-low"
        display_risk = "HIGH RISK" if high_risk else "LOW RISK"
        st.markdown(
            f'<div class="risk-badge {badge_class}">{display_risk}</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"API classification: `{risk_level}`")

    with metric_col3:
        st.metric(
            "Decision Threshold",
            formatted_threshold,
            help="Configured probability cutoff loaded from the model bundle.",
        )

    st.markdown(
        """
        <div class="result-note">
        Classification is determined by comparing predicted probability with
        the configured decision threshold. A lower score does not mean
        <strong>zero risk</strong>; <code>LOW_RISK</code> only means the
        score is below the configured cutoff.
        </div>
        """,
        unsafe_allow_html=True,
    )

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.plotly_chart(
            probability_gauge(probability, threshold),
            width="stretch",
            key="default_probability_gauge",
        )

    with chart_col2:
        st.plotly_chart(
            probability_vs_threshold(probability, threshold),
            width="stretch",
            key="probability_vs_threshold",
        )

    _render_explanation(prediction)
