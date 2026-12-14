"""Offline Model Performance Dashboard rendering tests."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STREAMLIT_APP = PROJECT_ROOT / "app" / "streamlit_app.py"
PERFORMANCE_SECTION = "Model Performance Dashboard"


def test_performance_dashboard_renders_reports_without_fastapi() -> None:
    app_test = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    app_test.run(timeout=30)

    assert len(app_test.exception) == 0

    navigation = next(
        (radio for radio in app_test.radio if radio.label == "Navigation"),
        None,
    )
    assert navigation is not None

    app_test = navigation.set_value(PERFORMANCE_SECTION).run(timeout=30)

    assert len(app_test.exception) == 0

    rendered_markdown = "\n".join(item.value for item in app_test.markdown)
    rendered_subheaders = "\n".join(item.value for item in app_test.subheader)
    rendered_captions = "\n".join(item.value for item in app_test.caption)
    rendered_info = "\n".join(item.value for item in app_test.info)
    rendered_warning = "\n".join(item.value for item in app_test.warning)
    rendered = "\n".join([rendered_markdown, rendered_subheaders, rendered_captions, rendered_info, rendered_warning])

    assert "Model Performance Dashboard" in rendered
    assert "FastAPI not required" in rendered or "FastAPI connection" in rendered

    for required in (
        "ROC-AUC",
        "Average Precision",
        "F1",
        "Balanced Accuracy",
        "Brier Score",
        "Complete Classification Metrics",
        "Probability Quality",
        "Confusion Matrix",
        "ROC Curve",
        "Precision-Recall Curve",
        "Calibration Curve",
        "Decision Threshold Analysis",
        "Cross-Validation Model Comparison",
        "Per-Class Performance",
        "Model Limitations",
        "Synthetic-data limitation",
    ):
        assert required in rendered, required

    metric_labels = {metric.label for metric in app_test.metric}
    for required in ("ROC-AUC", "Average Precision", "F1", "Balanced Accuracy", "Brier Score"):
        assert required in metric_labels

    # The performance branch returns before `_render_assessment_page`, so no
    # customer form or FastAPI client is constructed on this page.
    assert not any(form_submit.label == "Predict Credit Risk" for form_submit in app_test.form_submit_button)


def test_performance_dashboard_tables_render_without_pyarrow() -> None:
    app_test = AppTest.from_file(str(STREAMLIT_APP), default_timeout=30)
    app_test.session_state["navigation"] = PERFORMANCE_SECTION
    app_test.run(timeout=30)

    assert len(app_test.exception) == 0
    rendered = "\n".join(item.value for item in app_test.markdown)

    assert "Matthews Correlation Coefficient" in rendered
    assert "Expected Calibration Error" in rendered
    assert "Calibration Intercept" in rendered
    assert "Calibration Slope" in rendered
    assert "No Default" in rendered or "no_default" in rendered
