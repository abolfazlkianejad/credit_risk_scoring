"""Professional Streamlit dashboard for Credit Risk Scoring.

Streamlit collects raw customer input and renders results. It never loads a
Joblib model, performs preprocessing, engineers features, or computes model
predictions; every prediction is obtained from FastAPI over HTTP.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional convenience dependency
    load_dotenv = None  # type: ignore[assignment]

if load_dotenv is not None:
    load_dotenv(PROJECT_ROOT / ".env", override=False)

from app.components.input_form import render_input_form  # noqa: E402
from app.components.performance_dashboard import render_performance_dashboard  # noqa: E402
from app.components.prediction_result import render_prediction_result  # noqa: E402
from app.services.api_client import (  # noqa: E402
    APIClientError,
    APIConnectionError,
    APIHTTPError,
    APIResponseError,
    CreditRiskAPIClient,
)
from src.api.schemas import PredictionResponse  # noqa: E402


APP_TITLE = "Credit Risk Scoring System"
APP_SUBTITLE = "Machine Learning Powered Credit Default Risk Assessment"


def _inject_css() -> None:
    """Apply a clean, responsive banking-dashboard visual theme."""

    st.markdown(
        """
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

            :root {
                --navy: #0F172A;
                --blue: #1D4ED8;
                --blue-soft: #EFF6FF;
                --teal: #0F766E;
                --red: #B91C1C;
                --muted: #64748B;
                --border: #E2E8F0;
                --surface: #FFFFFF;
                --background: #F5F7FB;
            }

            html, body, [class*="css"], [data-testid="stAppViewContainer"] {
                font-family: 'Inter', 'Segoe UI', sans-serif;
            }

            [data-testid="stAppViewContainer"] {
                background:
                    radial-gradient(circle at top right, #E0EAFF 0, transparent 34rem),
                    var(--background);
            }

            [data-testid="stHeader"] { background: transparent; }

            .block-container {
                max-width: 1280px;
                padding-top: 1.4rem;
                padding-bottom: 3rem;
            }

            .hero {
                background: linear-gradient(135deg, #0F172A 0%, #172554 55%, #1D4ED8 100%);
                border-radius: 24px;
                padding: 2rem 2.2rem;
                color: white;
                box-shadow: 0 18px 45px rgba(15, 23, 42, 0.16);
                margin-bottom: 1.4rem;
            }

            .hero-title {
                font-size: clamp(1.8rem, 3vw, 2.65rem);
                font-weight: 800;
                letter-spacing: -0.035em;
                line-height: 1.12;
                margin: 0 0 .55rem 0;
            }

            .hero-subtitle {
                color: #DCE7FF;
                font-size: 1.03rem;
                margin: 0;
            }

            .hero-top {
                display: flex;
                justify-content: space-between;
                align-items: flex-start;
                gap: 1rem;
                flex-wrap: wrap;
            }

            .status-pill {
                border-radius: 999px;
                padding: .48rem .9rem;
                font-weight: 700;
                font-size: .82rem;
                border: 1px solid rgba(255,255,255,.22);
                background: rgba(255,255,255,.12);
                white-space: nowrap;
            }

            .status-pill.online { color: #BBF7D0; }
            .status-pill.offline { color: #FECACA; }
            .status-pill.warning { color: #FDE68A; }

            .section-label {
                color: var(--muted);
                font-size: .8rem;
                font-weight: 700;
                letter-spacing: .08em;
                text-transform: uppercase;
            }

            [data-testid="stForm"] {
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 20px;
                padding: 1.4rem 1.45rem 1.2rem 1.45rem;
                box-shadow: 0 8px 28px rgba(15, 23, 42, .055);
            }

            [data-testid="stForm"] h3 {
                color: var(--navy);
                font-size: 1.05rem;
                margin-top: .75rem;
                margin-bottom: .65rem;
                padding-bottom: .4rem;
                border-bottom: 1px solid #EEF2F7;
            }

            [data-testid="stMetric"] {
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 18px;
                padding: 1rem 1.1rem;
                box-shadow: 0 8px 24px rgba(15, 23, 42, .045);
                min-height: 124px;
            }

            [data-testid="stMetricLabel"] { color: var(--muted); font-weight: 600; }
            [data-testid="stMetricValue"] {
                color: var(--navy);
                font-size: clamp(1.35rem, 2vw, 1.8rem);
                font-weight: 800;
            }

            [data-testid="stFormSubmitButton"] button,
            [data-testid="stButton"] button {
                border-radius: 12px;
                min-height: 3rem;
                font-weight: 700;
                width: 100%;
            }

            [data-testid="stFormSubmitButton"] button[kind="primary"],
            [data-testid="stButton"] button[kind="primary"] {
                background: var(--blue);
                color: white;
                border: 0;
            }

            [data-testid="stFormSubmitButton"] button[kind="primary"]:hover,
            [data-testid="stButton"] button[kind="primary"]:hover {
                background: #1E40AF;
                color: white;
            }

            [data-testid="stCaptionContainer"], .stCaption { color: var(--muted); }

            .risk-badge {
                display: inline-block;
                margin-top: -.3rem;
                padding: .38rem .75rem;
                border-radius: 999px;
                font-size: .78rem;
                font-weight: 800;
                letter-spacing: .04em;
                width: fit-content;
            }

            .risk-badge-low { color: #065F46; background: #D1FAE5; }
            .risk-badge-high { color: #991B1B; background: #FEE2E2; }

            .result-note {
                border-left: 4px solid var(--blue);
                background: var(--blue-soft);
                border-radius: 12px;
                padding: 1rem 1.1rem;
                margin: 1rem 0 1.2rem 0;
                color: #334155;
                line-height: 1.55;
            }

            .sidebar-card {
                background: var(--surface);
                border: 1px solid var(--border);
                border-radius: 16px;
                padding: 1rem;
                margin-bottom: .75rem;
            }

            @media (max-width: 768px) {
                .block-container { padding-left: 1rem; padding-right: 1rem; }
                .hero { padding: 1.4rem; border-radius: 18px; }
                [data-testid="stForm"] { padding: 1rem; }
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(api_connected: bool, model_ready: bool, detail: str = "") -> None:
    """Render dashboard title, subtitle, and real API connection status."""

    if not api_connected:
        pill_class = "offline"
        status_text = "API Offline"
    elif not model_ready:
        pill_class = "warning"
        status_text = "API Online · Model Not Ready"
    else:
        pill_class = "online"
        status_text = "API Online · Model Ready"

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-top">
                <div>
                    <h1 class="hero-title">{APP_TITLE}</h1>
                    <p class="hero-subtitle">{APP_SUBTITLE}</p>
                </div>
                <div class="status-pill {pill_class}">● {status_text}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not api_connected:
        message = "Credit Risk API is unavailable. Start the FastAPI backend and retry."
        if detail:
            message = f"{message} {detail}"
        st.error(message, icon=":material/cloud_off:")
    elif not model_ready:
        st.warning(
            "The API is reachable, but the prediction model is not ready. "
            "Check backend health and model artifact availability.",
            icon=":material/warning:",
        )


def _render_sidebar(api_connected: bool, model_ready: bool) -> None:
    """Render concise operational context and connection settings."""

    with st.sidebar:
        st.markdown(
            f"""
            <div class="sidebar-card">
                <strong>API status</strong><br>
                {'Connected' if api_connected else 'Unavailable'}<br>
                <span style="color:#64748B;font-size:.85rem;">
                    Model {'ready' if model_ready else 'not ready'}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("### Connection")
        st.code(os.getenv("API_BASE_URL", "http://127.0.0.1:8000"), language=None)
        st.caption("Set `API_BASE_URL` in your environment or `.env`.")

        st.markdown("### Scope")
        st.caption(
            "Portfolio demonstration only. Not certified lending, automated "
            "approval, fairness review, or production credit advice."
        )


def _friendly_prediction_error(exc: APIClientError) -> str:
    """Return clear user-facing errors without internal stack traces."""

    if isinstance(exc, APIConnectionError):
        return (
            "Backend unavailable. Start FastAPI at `API_BASE_URL`, verify "
            f"`/health`, and try again. Details: {exc}"
        )

    if isinstance(exc, APIHTTPError):
        return (
            "The Credit Risk API rejected the request or could not complete "
            f"prediction. {exc}"
        )

    if isinstance(exc, APIResponseError):
        return f"The API returned an invalid response. {exc}"

    return f"Prediction failed. {exc}"


ASSESSMENT_SECTION = "Customer Risk Assessment"
PERFORMANCE_SECTION = "Model Performance Dashboard"


def _render_performance_page() -> None:
    """Render the offline reports page without contacting FastAPI."""

    render_performance_dashboard()
    st.divider()
    st.caption(
        "Decision-support prototype on synthetic data · offline aggregate "
        "reports · no causal explanation · not certified lending."
    )


def _render_assessment_page() -> None:
    """Render customer form, calibrated prediction, and API failure states."""

    if "last_prediction" not in st.session_state:
        st.session_state["last_prediction"] = None

    if "prediction_error" not in st.session_state:
        st.session_state["prediction_error"] = None

    api_client = CreditRiskAPIClient()

    api_connected = False
    model_ready = False
    health_detail = ""

    try:
        health = api_client.check_health()
    except APIClientError as exc:
        health_detail = str(exc)
    else:
        api_connected = True
        model_ready = (
            health.model_loaded and health.model_artifact_available
        )

    _render_header(api_connected, model_ready, health_detail)
    _render_sidebar(api_connected, model_ready)

    st.markdown(
        """
        <div class="section-label">Customer Risk Assessment</div>
        <p style="color:#64748B;margin-top:.35rem;">
            Enter raw customer information. Required fields are validated in
            the form and sent to FastAPI; preprocessing, feature engineering,
            calibration, thresholding, and inference remain server-side.
            Results are decision support, not automated lending decisions.
        </p>
        """,
        unsafe_allow_html=True,
    )

    customer_data = render_input_form()

    if customer_data is not None:
        st.session_state["prediction_error"] = None

        try:
            with st.spinner("Running calibrated risk assessment..."):
                prediction = api_client.predict(customer_data)
        except APIClientError as exc:
            st.session_state["last_prediction"] = None
            st.session_state["prediction_error"] = _friendly_prediction_error(exc)
        else:
            st.session_state["last_prediction"] = prediction.model_dump(mode="json")
            st.session_state["prediction_error"] = None

    if st.session_state["prediction_error"]:
        st.error(st.session_state["prediction_error"], icon=":material/error:")

    last_prediction = st.session_state["last_prediction"]

    if last_prediction:
        render_prediction_result(PredictionResponse.model_validate(last_prediction))
    elif customer_data is None and not st.session_state["prediction_error"]:
        st.info(
            "Complete the customer profile and select **Predict Credit Risk** "
            "to see calibrated probability, threshold, classification, charts, "
            "and explanation.",
            icon=":material/analytics:",
        )

    st.divider()
    st.caption(
        "Decision support only · synthetic-data portfolio prototype · "
        "not certified lending · no causal explanation · probability and "
        "threshold outputs reflect the packaged calibrated model."
    )

    api_client.close()


def main() -> None:
    """Run the Streamlit dashboard."""

    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_css()

    with st.sidebar:
        st.markdown("## Credit Risk Scoring")
        st.caption("Calibrated ML decision-support prototype")
        section = st.radio(
            "Navigation",
            [ASSESSMENT_SECTION, PERFORMANCE_SECTION],
            index=0,
            key="navigation",
        )
        st.markdown("---")
        st.caption(
            "**Synthetic-data limitation.** This portfolio project uses a "
            "synthetic/demo dataset; outputs do not demonstrate real-world "
            "banking performance, fairness, compliance, or production safety."
        )

    if section == PERFORMANCE_SECTION:
        _render_performance_page()
        return

    _render_assessment_page()


if __name__ == "__main__":
    main()
