"""Customer input form for credit-risk assessment."""

from __future__ import annotations

import math
from enum import StrEnum
from typing import Any

import streamlit as st

from src.api.schemas import (
    CATEGORICAL_OPTIONS,
    CreditDefaultOnFile,
    LoanGrade,
    LoanIntent,
    PersonHomeOwnership,
    SAMPLE_CUSTOMER,
)


FIELD_LABELS: dict[str, str] = {
    "person_age": "Age",
    "person_income": "Annual Income",
    "person_emp_length": "Employment Length",
    "loan_amnt": "Loan Amount",
    "loan_int_rate": "Annual Interest Rate",
    "loan_percent_income": "Loan Percent Income",
    "cb_person_cred_hist_length": "Credit History Length",
    "person_home_ownership": "Home Ownership",
    "loan_intent": "Loan Purpose",
    "loan_grade": "Loan Grade",
    "cb_person_default_on_file": "Default on File",
}


NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "person_age": (18, 120),
    "person_income": (1, 10_000_000),
    "person_emp_length": (0, 60),
    "loan_amnt": (1, 1_000_000),
    "loan_int_rate": (0.01, 100),
    "loan_percent_income": (0, 10),
    "cb_person_cred_hist_length": (0, 100),
}


def _field_label(field: str) -> str:
    """Return a user-friendly label for validation messages."""

    return FIELD_LABELS.get(field, field.replace("_", " ").title())


def _categorical_options(field: str, enum_type: type[StrEnum]) -> list[str]:
    """Return supported categories from shared schema/configuration."""

    options = CATEGORICAL_OPTIONS.get(field)

    if options:
        return options

    return [member.value for member in enum_type]


def _number(
    label: str,
    value: int | float,
    *,
    min_value: int | float,
    max_value: int | float,
    step: int | float,
    help_text: str,
    integer: bool = False,
) -> int | float:
    """Render a validated numeric input."""

    if integer:
        return st.number_input(
            label,
            min_value=int(min_value),
            max_value=int(max_value),
            value=int(value),
            step=int(step),
            help=help_text,
        )

    return st.number_input(
        label,
        min_value=float(min_value),
        max_value=float(max_value),
        value=float(value),
        step=float(step),
        format="%.2f",
        help=help_text,
    )


def validate_customer_input(customer: dict[str, Any]) -> list[str]:
    """Return user-friendly validation errors for all 11 raw features."""

    errors: list[str] = []

    numeric_fields = [
        *NUMERIC_RANGES.keys(),
    ]

    for field in numeric_fields:
        value = customer.get(field)

        if value is None:
            errors.append(f"{_field_label(field)} is required.")
            continue

        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append(f"{_field_label(field)} must be numeric.")
            continue

        if not math.isfinite(float(value)):
            errors.append(f"{_field_label(field)} must be a finite number.")
            continue

        minimum, maximum = NUMERIC_RANGES[field]
        if not minimum <= value <= maximum:
            errors.append(
                f"{_field_label(field)} must be between "
                f"{minimum:g} and {maximum:g}."
            )

    for field, options in CATEGORICAL_OPTIONS.items():
        value = customer.get(field)

        if value is None or value == "":
            errors.append(f"{_field_label(field)} is required.")
        elif str(value) not in options:
            errors.append(
                f"{_field_label(field)} has an unsupported category."
            )

    return errors


def render_input_form() -> dict[str, Any] | None:
    """Render the organized form and return raw customer data on submission.

    Returns ``None`` until the user submits; returns ``None`` with visible
    errors when submitted values are invalid. No prediction logic lives here.
    """

    sample = SAMPLE_CUSTOMER

    with st.form("customer_risk_form", clear_on_submit=False):
        # ------------------------------
        # 1. Personal Information
        # ------------------------------
        st.markdown("### 1. Personal Information")
        personal_col1, personal_col2, personal_col3 = st.columns(3)

        with personal_col1:
            person_age = _number(
                "Age",
                sample["person_age"],
                min_value=18,
                max_value=120,
                step=1,
                integer=True,
                help_text="Applicant age in years.",
            )

        with personal_col2:
            person_income = _number(
                "Annual Income",
                sample["person_income"],
                min_value=1,
                max_value=10_000_000,
                step=1000,
                help_text="Annual income before taxes.",
            )

        with personal_col3:
            home_options = _categorical_options(
                "person_home_ownership",
                PersonHomeOwnership,
            )
            home_default = str(sample["person_home_ownership"])
            home_index = home_options.index(home_default) if home_default in home_options else 0
            person_home_ownership = st.selectbox(
                "Home Ownership",
                options=home_options,
                index=home_index,
                help="Current home-ownership status.",
            )

        # ------------------------------
        # 2. Employment Information
        # ------------------------------
        st.markdown("### 2. Employment Information")
        employment_col1, employment_col2, employment_col3 = st.columns(3)

        with employment_col1:
            person_emp_length = st.slider(
                "Employment Length (years)",
                min_value=0.0,
                max_value=60.0,
                value=float(sample["person_emp_length"]),
                step=0.5,
                help="Years at the current or most recent employer.",
            )

        with employment_col2:
            st.caption("Employment context")
            st.info(
                "Employment history is assessed together with income, "
                "loan size, and repayment burden.",
                icon=":material/work:",
            )

        with employment_col3:
            st.caption("Validation")
            st.success(
                "Required numeric values are checked before submission.",
                icon=":material/check_circle:",
            )

        # ------------------------------
        # 3. Loan Information
        # ------------------------------
        st.markdown("### 3. Loan Information")
        loan_col1, loan_col2, loan_col3 = st.columns(3)

        with loan_col1:
            loan_amnt = _number(
                "Loan Amount",
                sample["loan_amnt"],
                min_value=1,
                max_value=1_000_000,
                step=500,
                help_text="Amount requested or currently borrowed.",
            )

        with loan_col2:
            loan_int_rate = st.slider(
                "Annual Interest Rate (%)",
                min_value=0.01,
                max_value=100.0,
                value=float(sample["loan_int_rate"]),
                step=0.05,
                help="Annual interest rate applied to the loan.",
            )

        with loan_col3:
            loan_percent_income = st.slider(
                "Loan Percent Income",
                min_value=0.0,
                max_value=10.0,
                value=float(sample["loan_percent_income"]),
                step=0.01,
                help="Loan amount divided by annual income.",
            )

        loan_detail_col1, loan_detail_col2 = st.columns(2)

        with loan_detail_col1:
            intent_options = _categorical_options("loan_intent", LoanIntent)
            intent_default = str(sample["loan_intent"])
            intent_index = intent_options.index(intent_default) if intent_default in intent_options else 0
            loan_intent = st.selectbox(
                "Loan Purpose",
                options=intent_options,
                index=intent_index,
                help="Reason for requesting the loan.",
            )

        with loan_detail_col2:
            grade_options = _categorical_options("loan_grade", LoanGrade)
            grade_default = str(sample["loan_grade"])
            grade_index = grade_options.index(grade_default) if grade_default in grade_options else 0
            loan_grade = st.selectbox(
                "Loan Grade",
                options=grade_options,
                index=grade_index,
                help="Lender-assigned credit grade for this loan.",
            )

        # ------------------------------
        # 4. Credit History
        # ------------------------------
        st.markdown("### 4. Credit History")
        credit_col1, credit_col2, credit_col3 = st.columns(3)

        with credit_col1:
            cb_person_cred_hist_length = st.slider(
                "Credit History Length (years)",
                min_value=0,
                max_value=100,
                value=int(sample["cb_person_cred_hist_length"]),
                step=1,
                help="Length of credit history in years.",
            )

        with credit_col2:
            default_options = _categorical_options(
                "cb_person_default_on_file",
                CreditDefaultOnFile,
            )
            default_default = str(sample["cb_person_default_on_file"])
            default_index = (
                default_options.index(default_default)
                if default_default in default_options
                else 0
            )
            cb_person_default_on_file = st.selectbox(
                "Default on File",
                options=default_options,
                index=default_index,
                help="Whether a historical default appears on file.",
            )

        with credit_col3:
            st.caption("Application fields")
            st.markdown("**11 raw features**")
            st.caption("All required inputs are sent to the FastAPI backend.")

        st.markdown("")
        submitted = st.form_submit_button(
            "Predict Credit Risk",
            type="primary",
            width="stretch",
        )

    if not submitted:
        return None

    customer_data: dict[str, Any] = {
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length,
    }

    errors = validate_customer_input(customer_data)

    if errors:
        for error in errors:
            st.error(error)
        return None

    # Validation above guarantees numeric fields are present and finite.
    return {
        "person_age": int(person_age or 0),
        "person_income": float(person_income or 0),
        "person_home_ownership": person_home_ownership,
        "person_emp_length": float(person_emp_length or 0),
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": float(loan_amnt or 0),
        "loan_int_rate": float(loan_int_rate or 0),
        "loan_percent_income": float(loan_percent_income or 0),
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": int(cb_person_cred_hist_length or 0),
    }
