"""Shared raw-feature validation constraints for API and inference."""

from typing import Final

NUMERICAL_FEATURE_RANGES: Final[dict[str, tuple[float, float]]] = {
    "person_age": (18, 120),
    "person_income": (1, 10_000_000),
    "person_emp_length": (0, 60),
    "loan_amnt": (1, 1_000_000),
    "loan_int_rate": (0.01, 100),
    "loan_percent_income": (0, 10),
    "cb_person_cred_hist_length": (0, 100),
}

INTEGER_NUMERICAL_FEATURES: Final[set[str]] = {
    "person_age",
    "cb_person_cred_hist_length",
}
