"""Automated Streamlit rendering tests; no live backend is required."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STREAMLIT_APP = PROJECT_ROOT / "app" / "streamlit_app.py"


def test_streamlit_app_renders_and_handles_no_prediction() -> None:
    app_test = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    app_test.run(timeout=30)

    assert len(app_test.exception) == 0
    rendered_markdown = "\n".join(item.value for item in app_test.markdown)

    assert "Credit Risk Scoring System" in rendered_markdown
    assert "Machine Learning Powered Credit Default Risk Assessment" in rendered_markdown
    assert any(
        submit_button.label == "Predict Credit Risk"
        for submit_button in app_test.form_submit_button
    )

    field_labels = {text_input.label for text_input in app_test.text_input}
    numeric_labels = {number_input.label for number_input in app_test.number_input}
    slider_labels = {slider.label for slider in app_test.slider}
    select_labels = {selectbox.label for selectbox in app_test.selectbox}
    all_labels = field_labels | numeric_labels | slider_labels | select_labels

    assert "Age" in all_labels
    assert "Annual Income" in all_labels
    assert "Employment Length (years)" in all_labels
    assert "Home Ownership" in all_labels
    assert "Loan Amount" in all_labels
    assert "Annual Interest Rate (%)" in all_labels
    assert "Loan Percent Income" in all_labels
    assert "Loan Purpose" in all_labels
    assert "Loan Grade" in all_labels
    assert "Credit History Length (years)" in all_labels
    assert "Default on File" in all_labels


def test_streamlit_renders_actual_prediction_state() -> None:
    app_test = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    app_test.session_state["last_prediction"] = {
        "default_probability": 0.2439,
        "risk_level": "LOW_RISK",
        "decision_threshold": 0.4,
    }
    app_test.session_state["prediction_error"] = None
    app_test.run(timeout=30)

    assert len(app_test.exception) == 0

    metrics = {metric.label: metric.value for metric in app_test.metric}

    assert metrics["Default Probability"] == "24.39%"
    assert metrics["Risk Classification"] == "LOW_RISK"
    assert metrics["Decision Threshold"] == "40.00%"

    rendered = "\n".join(item.value for item in app_test.markdown)
    captions = "\n".join(item.value for item in app_test.caption)
    assert "Prediction Explanation" in rendered
    assert "causal drivers" in captions
    assert "not claim causal explanation" in captions.lower()
