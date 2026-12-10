from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # ذخیرهٔ نمودار بدون نیاز به پنجرهٔ گرافیکی

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from pydantic import BaseModel, PositiveInt


class ExplainSettings(BaseModel):
    sample_size: PositiveInt
    random_state: int
    max_display: PositiveInt
    output_dir: Path


class ModelExplainer:
    def __init__(
        self,
        model: LGBMClassifier,
        settings: ExplainSettings,
    ) -> None:
        self.model = model
        self.settings = settings

    def explain(self, x_model: pd.DataFrame) -> shap.Explanation:
        """Explain binary default-risk predictions in raw-margin units."""
        if x_model.empty:
            raise ValueError("x_model is empty.")

        if not x_model.columns.is_unique:
            raise ValueError("x_model has duplicate feature names.")

        try:
            classes = np.asarray(self.model.classes_)
            expected_names = list(self.model.feature_name_)
        except AttributeError as exc:
            raise ValueError(
                "Expected a fitted LGBMClassifier, not an unfitted model or pipeline."
            ) from exc

        if not np.array_equal(classes, np.array([0, 1])):
            raise ValueError(
                f"Expected classes [0, 1] with 1 = default; got {classes.tolist()}."
            )

        actual_names = list(x_model.columns)
        if actual_names != expected_names:
            raise ValueError(
                "Feature names or their order differ from model training. "
                f"Expected: {expected_names}; received: {actual_names}."
            )

        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in x_model.dtypes):
            raise ValueError(
                "x_model must contain numeric, model-ready features. "
                "Apply the fitted training preprocessor first."
            )

        x_sample = x_model.sample(
            n=min(self.settings.sample_size, len(x_model)),
            random_state=self.settings.random_state,
        )

        contributions = np.asarray(
            self.model.predict(
                x_sample,
                pred_contrib=True,
                validate_features=True,
            )
        )

        expected_shape = (len(x_sample), x_sample.shape[1] + 1)
        if contributions.shape != expected_shape:
            raise ValueError(
                f"Unexpected contribution shape: {contributions.shape}; "
                f"expected {expected_shape}."
            )

        raw_scores = np.asarray(
            self.model.predict(
                x_sample,
                raw_score=True,
                validate_features=True,
            )
        ).reshape(-1)

        reconstructed_scores = contributions.sum(axis=1)
        if not np.allclose(
            reconstructed_scores,
            raw_scores,
            rtol=1e-5,
            atol=1e-5,
        ):
            raise ValueError(
                "SHAP contributions do not reconstruct model raw scores. "
                "Check feature alignment and model iteration settings."
            )

        return shap.Explanation(
            values=contributions[:, :-1],
            base_values=contributions[:, -1],
            data=x_sample.to_numpy(),
            feature_names=actual_names,
            instance_names=[str(index) for index in x_sample.index],
        )

    def save_plots(
        self,
        explanation: shap.Explanation,
        sample_position: int = 0,
    ) -> dict[str, Path]:
        """Save global beeswarm and one local waterfall plot."""
        values = np.asarray(explanation.values)

        if values.ndim != 2 or values.shape[0] == 0:
            raise ValueError("Expected a non-empty, two-dimensional explanation.")

        if not 0 <= sample_position < values.shape[0]:
            raise IndexError(
                f"sample_position must be between 0 and {values.shape[0] - 1}."
            )

        self.settings.output_dir.mkdir(parents=True, exist_ok=True)
        max_display = min(self.settings.max_display, values.shape[1])

        beeswarm_path = self.settings.output_dir / "lightgbm_beeswarm.png"
        waterfall_path = self.settings.output_dir / "lightgbm_waterfall.png"

        shap.plots.beeswarm(
            explanation,
            max_display=max_display,
            show=False,
        )
        figure = plt.gcf()
        figure.savefig(beeswarm_path, dpi=160, bbox_inches="tight")
        plt.close(figure)

        shap.plots.waterfall(
            explanation[sample_position],
            max_display=max_display,
            show=False,
        )
        figure = plt.gcf()
        figure.savefig(waterfall_path, dpi=160, bbox_inches="tight")
        plt.close(figure)

        return {
            "beeswarm": beeswarm_path,
            "waterfall": waterfall_path,
        }
