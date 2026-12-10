"""Tune a LightGBM credit-risk model with leakage-safe cross-validation."""

import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.data.config_loader import load_config
from src.features.build_features import FeaturePipelineBuilder


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class ModelTuner:
    """Tune LightGBM on the training split and save the fitted model."""

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        """
        Args:
            config_path: Path to the project's YAML configuration.
        """
        self.config = load_config(config_path)
        self.random_state: int = self.config.project.random_state
        self.builder = FeaturePipelineBuilder(self.config)

        self.num_cols: list[str] = [
            *self.config.schema_info.numerical_features,
            "loan_to_income_ratio",
            "loan_per_emp_year",
            "risk_burden_index",
        ]
        self.cat_cols: list[str] = list(
            self.config.schema_info.categorical_features
        )

        self.train_path = (
            Path(self.config.paths.primary_data) / "train.parquet"
        )
        self.models_dir = Path(self.config.paths.models_dir)
        self.preprocessor_path = (
            self.models_dir / "preprocessor.joblib"
        )

        if not self.train_path.is_file():
            raise FileNotFoundError(
                f"Training data not found: {self.train_path}. "
                "Run the data-splitting step first."
            )

        if not self.preprocessor_path.is_file():
            raise FileNotFoundError(
                f"Preprocessor not found: {self.preprocessor_path}. "
                "Run python -m src.features.build_features first."
            )

        self.preprocessor: ColumnTransformer = joblib.load(
            self.preprocessor_path
        )

        if not isinstance(self.preprocessor, ColumnTransformer):
            raise TypeError(
                "preprocessor.joblib must contain a fitted "
                "sklearn ColumnTransformer."
            )

        if not hasattr(self.preprocessor, "transformers_"):
            raise ValueError(
                "The saved preprocessor is not fitted. "
                "Run python -m src.features.build_features again."
            )

        # Detect an artifact generated from an older feature configuration.
        selected_columns = {
            name: list(columns)
            for name, _, columns in self.preprocessor.transformers_
            if name in {"num", "cat"}
        }
        if (
            selected_columns.get("num") != self.num_cols
            or selected_columns.get("cat") != self.cat_cols
        ):
            raise ValueError(
                "The saved preprocessor's feature columns do not match "
                "the current configuration. Run "
                "python -m src.features.build_features again."
            )

    def load_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        Load the training split and generate deterministic domain features.

        Returns:
            A feature DataFrame and the binary target Series.
        """
        logger.info("Loading training data from: %s", self.train_path)
        train_df = pd.read_parquet(self.train_path)

        target_col = self.config.schema_info.target_col
        id_col = self.config.schema_info.id_col

        required_raw_columns = {
            target_col,
            id_col,
            *self.config.schema_info.numerical_features,
            *self.cat_cols,
        }
        missing_raw = required_raw_columns - set(train_df.columns)
        if missing_raw:
            raise ValueError(
                "Training data is missing required columns: "
                f"{sorted(missing_raw)}"
            )

        y = train_df[target_col].copy()
        if y.isna().any() or not y.isin([0, 1]).all():
            raise ValueError(
                f"Target '{target_col}' must contain only 0 and 1, "
                "with no missing values."
            )
        if y.nunique() != 2:
            raise ValueError(
                f"Target '{target_col}' must contain both classes."
            )

        # Neither the target nor the customer ID is a model feature.
        X_raw = train_df.drop(columns=[target_col, id_col])
        X_engineered = self.builder.engineer_domain_features(X_raw)

        feature_columns = self.num_cols + self.cat_cols
        missing_features = set(feature_columns) - set(
            X_engineered.columns
        )
        if missing_features:
            raise ValueError(
                "Feature engineering did not produce: "
                f"{sorted(missing_features)}"
            )

        X = X_engineered.loc[:, feature_columns].copy()

        logger.info(
            "Ready for tuning: %d rows, %d input features",
            X.shape[0],
            X.shape[1],
        )
        return X, y

    def objective(
        self,
        trial: optuna.Trial,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> float:
        """
        Evaluate one Optuna trial using stratified five-fold ROC-AUC.

        Args:
            trial: Current Optuna trial supplying candidate parameters.
            X: Engineered but not yet fitted/preprocessed features.
            y: Binary target aligned with X.

        Returns:
            Mean ROC-AUC across the five validation folds.
        """
        params = {
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "class_weight": "balanced",
            "random_state": self.random_state,
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 1000, step=100
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "num_leaves": trial.suggest_int(
                "num_leaves", 15, 127
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 10, 100
            ),
            "subsample": trial.suggest_float(
                "subsample", 0.6, 1.0
            ),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "reg_alpha": trial.suggest_float(
                "reg_alpha", 1e-3, 10.0, log=True
            ),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 10.0, log=True
            ),
            "verbose": -1,
        }

        cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=self.random_state,
        )
        auc_scores: list[float] = []
        best_iterations: list[int] = []

        for train_idx, val_idx in cv.split(X, y):
            X_fold_train = X.iloc[train_idx]
            X_fold_val = X.iloc[val_idx]
            y_fold_train = y.iloc[train_idx]
            y_fold_val = y.iloc[val_idx]

            # A new, unfitted preprocessor is created for each fold.
            fold_preprocessor = self.builder.build_preprocessor(
                self.num_cols,
                self.cat_cols,
            )
            X_train_processed = fold_preprocessor.fit_transform(
                X_fold_train
            )
            X_val_processed = fold_preprocessor.transform(
                X_fold_val
            )

            model = lgb.LGBMClassifier(**params)
            model.fit(
                X_train_processed,
                y_fold_train,
                eval_set=[(X_val_processed, y_fold_val)],
                callbacks=[
                    lgb.early_stopping(
                        stopping_rounds=50,
                        verbose=False,
                    )
                ],
            )

            best_iteration = int(model.best_iteration_)
            if best_iteration < 1:
                raise RuntimeError(
                    "Early stopping did not return a valid "
                    "best_iteration_."
                )

            probabilities = model.predict_proba(
                X_val_processed,
                num_iteration=best_iteration,
            )[:, 1]

            auc_scores.append(
                float(roc_auc_score(y_fold_val, probabilities))
            )
            best_iterations.append(best_iteration)

        trial.set_user_attr("best_iterations", best_iterations)
        return float(np.mean(auc_scores))

    def run_tuning(self, n_trials: int = 15) -> None:
        """
        Optimize hyperparameters and train the final model.

        Args:
            n_trials: Number of Optuna trials; must be positive.

        Returns:
            None. Saves the fitted LightGBM model to models_dir.
        """
        if n_trials < 1:
            raise ValueError("n_trials must be at least 1.")

        logger.info("=== Starting Hyperparameter Tuning with Optuna ===")
        X, y = self.load_data()

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=self.random_state
            ),
        )
        study.optimize(
            lambda trial: self.objective(trial, X, y),
            n_trials=n_trials,
        )

        logger.info("Best cross-validation ROC-AUC: %.4f", study.best_value)
        logger.info("Best hyperparameters: %s", study.best_params)

        best_iterations = study.best_trial.user_attrs[
            "best_iterations"
        ]
        final_n_estimators = max(
            1,
            int(round(float(np.mean(best_iterations)))),
        )

        # The saved preprocessor was fitted on the full training split
        # by build_features.py. It was NOT used to score CV folds.
        X_final_processed = self.preprocessor.transform(X)

        final_params = {
            **study.best_params,
            "n_estimators": final_n_estimators,
            "objective": "binary",
            "metric": "auc",
            "boosting_type": "gbdt",
            "class_weight": "balanced",
            "random_state": self.random_state,
            "subsample_freq": 1,
            "verbose": -1,
        }
        final_model = lgb.LGBMClassifier(**final_params)
        final_model.fit(X_final_processed, y)

        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_path = (
            self.models_dir / "optimized_lightgbm_model.joblib"
        )
        joblib.dump(final_model, model_path)

        logger.info(
            "Final n_estimators: %d",
            final_n_estimators,
        )
        logger.info("Optimized model saved to: %s", model_path)


if __name__ == "__main__":
    tuner = ModelTuner()
    tuner.run_tuning(n_trials=15)
