"""Probability calibration utilities.

The calibrator is deliberately a small, serializable object so it can be
stored separately from the classifier and embedded in the production model
bundle.  Platt scaling is fitted on out-of-fold training probabilities only;
the final test split is never used to fit or tune it.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

PROBABILITY_EPSILON = 1e-12


class PlattCalibrator:
    """Platt scaling for binary default probabilities.

    The calibrator fits a one-dimensional logistic regression on the log-odds
    of the input probability.  A fitted calibrator is monotonic when its slope
    is positive, so it can improve probability quality without changing the
    ranking of observations.
    """

    def __init__(
        self,
        *,
        epsilon: float = PROBABILITY_EPSILON,
        random_state: int = 42,
    ) -> None:
        if not 0.0 < epsilon < 0.5:
            raise ValueError("epsilon must be in (0, 0.5).")

        self.epsilon = float(epsilon)
        self.random_state = int(random_state)
        self.model_: LogisticRegression | None = None
        self.slope_: float | None = None
        self.intercept_: float | None = None
        self.n_fit_samples_: int | None = None
        self.fit_positive_rate_: float | None = None

    @property
    def is_fitted(self) -> bool:
        """Return whether the calibrator has been fitted."""

        return self.model_ is not None

    def _logit(self, probabilities: np.ndarray) -> np.ndarray:
        clipped = np.clip(
            np.asarray(probabilities, dtype=float),
            self.epsilon,
            1.0 - self.epsilon,
        )
        return np.log(clipped / (1.0 - clipped))

    def fit(
        self,
        probabilities: Any,
        y_true: Any,
    ) -> PlattCalibrator:
        """Fit Platt scaling on out-of-fold probabilities.

        Args:
            probabilities: Out-of-fold default probabilities from the
                uncalibrated classifier.
            y_true: Binary labels aligned with ``probabilities``.

        Returns:
            The fitted calibrator.

        Raises:
            ValueError: If inputs are empty, misaligned, non-finite, outside
                ``[0, 1]``, contain fewer than two classes, or produce a
                non-positive slope.
        """

        probabilities_array = np.asarray(probabilities, dtype=float).ravel()
        y = np.asarray(y_true, dtype=int).ravel()

        if probabilities_array.shape[0] != y.shape[0]:
            raise ValueError(
                "probabilities and y_true must have the same length."
            )
        if probabilities_array.shape[0] == 0:
            raise ValueError("At least one sample is required for calibration.")
        if not np.isfinite(probabilities_array).all():
            raise ValueError("probabilities must be finite.")
        if (probabilities_array < 0.0).any() or (probabilities_array > 1.0).any():
            raise ValueError("probabilities must be in [0, 1].")
        if np.unique(y).size < 2:
            raise ValueError(
                "Calibration requires both default and non-default samples."
            )

        logits = self._logit(probabilities_array).reshape(-1, 1)

        model = LogisticRegression(
            C=1_000_000.0,
            solver="lbfgs",
            max_iter=1000,
            random_state=self.random_state,
        )
        model.fit(logits, y)

        slope = float(model.coef_[0][0])
        intercept = float(model.intercept_[0])

        if not np.isfinite(slope) or not np.isfinite(intercept):
            raise ValueError("Calibration produced a non-finite parameter.")
        if slope <= 0.0:
            raise ValueError(
                "Calibration slope must be positive to preserve ranking. "
                f"Received slope={slope:.6f}."
            )

        self.model_ = model
        self.slope_ = slope
        self.intercept_ = intercept
        self.n_fit_samples_ = int(y.shape[0])
        self.fit_positive_rate_ = float(y.mean())

        return self

    def transform(self, probabilities: Any) -> np.ndarray:
        """Apply the fitted calibration mapping to probabilities."""

        if self.model_ is None:
            raise RuntimeError("PlattCalibrator must be fitted before transform().")

        probabilities_array = np.asarray(probabilities, dtype=float)
        original_shape = probabilities_array.shape
        flat = probabilities_array.ravel()

        if not np.isfinite(flat).all():
            raise ValueError("probabilities must be finite.")
        if (flat < 0.0).any() or (flat > 1.0).any():
            raise ValueError("probabilities must be in [0, 1].")

        logits = self._logit(flat).reshape(-1, 1)
        calibrated = self.model_.predict_proba(logits)[:, 1]
        calibrated = np.clip(calibrated, 0.0, 1.0)

        return calibrated.reshape(original_shape)

    def fit_transform(self, probabilities: Any, y_true: Any) -> np.ndarray:
        """Fit the calibrator and return calibrated probabilities."""

        return self.fit(probabilities, y_true).transform(probabilities)

    def metadata(self) -> dict[str, Any]:
        """Return safe, informative calibration metadata."""

        return {
            "method": "platt_scaling",
            "fitted": self.is_fitted,
            "slope": self.slope_,
            "intercept": self.intercept_,
            "n_fit_samples": self.n_fit_samples_,
            "fit_positive_rate": self.fit_positive_rate_,
            "epsilon": self.epsilon,
        }
