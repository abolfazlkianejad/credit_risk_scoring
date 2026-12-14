"""
Model Training Module.
Trains baseline (Logistic Regression) and challenger (LightGBM) models for credit risk scoring.
"""

from pathlib import Path
import joblib
import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.config_loader import AppConfig, load_config


class ModelTrainer:
    """مسئولیت بارگذاری ویژگی‌ها، آموزش مدل‌ها و ذخیره‌سازی آرتیفکت‌های نهایی."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.random_state = config.project.random_state
        self.target_col = config.schema_info.target_col
        self.id_col = config.schema_info.id_col

    def load_feature_matrices(self) -> tuple[pd.DataFrame, pd.Series]:
        """
        بارگذاری ماتریس ویژگی و بردار تارگت آموزش، بدون نشت ستون‌های شناسه و برچسب.

        Training must never read the final test split. The held-out test data are
        reserved for final evaluation in ``src.models.evaluate_final_model``.

        Returns:
            X_train, y_train
        """
        feature_dir = Path(self.config.paths.feature_store)
        train_path = feature_dir / "train_features.parquet"

        if not train_path.exists():
            raise FileNotFoundError(
                f"Training feature dataset not found at {train_path}. "
                "Ensure build_features has been executed."
            )

        train_df = pd.read_parquet(train_path)

        drop_cols = [self.target_col, self.id_col]

        x_train = train_df.drop(columns=drop_cols)
        y_train = train_df[self.target_col].astype(int)

        return x_train, y_train

    def train_logistic_regression(self, x_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
        """
        آموزش مدل رگرسیون لجستیک به عنوان Baseline استاندارد و خطی.
        استفاده از class_weight='balanced' برای تنظیم اثر نامتوازنی کلاس‌ها.
        """
        print("Training Logistic Regression Baseline...")
        model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=self.random_state,
        )
        model.fit(x_train, y_train)
        return model

    def train_lightgbm(self, x_train: pd.DataFrame, y_train: pd.Series) -> lgb.LGBMClassifier:
        """
        آموزش مدل LightGBM به عنوان مدل چالش‌گر غیرخطی پرسرعت و دقیق.
        """
        print("Training LightGBM Classifier...")
        model = lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            random_state=self.random_state,
            verbose=-1,
        )
        model.fit(x_train, y_train)
        return model


def run_training_pipeline() -> None:
    """اجرای پایپ‌لاین آموزش و ذخیره مدل‌ها."""
    print("--- Starting Model Training Pipeline ---")
    config = load_config()
    trainer = ModelTrainer(config)

    x_train, y_train = trainer.load_feature_matrices()
    print(f"X_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
    print("Final test split is not loaded during training.")

    # ۱. آموزش مدل پایه
    lr_model = trainer.train_logistic_regression(x_train, y_train)

    # ۲. آموزش مدل بوستینگ پیشرفته
    lgb_model = trainer.train_lightgbm(x_train, y_train)

    # مسیر ذخیره مدل‌ها
    models_dir = Path(config.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    lr_path = models_dir / "logistic_regression_baseline.joblib"
    lgb_path = models_dir / "lightgbm_model.joblib"

    joblib.dump(lr_model, lr_path)
    joblib.dump(lgb_model, lgb_path)

    print(f"Saved Logistic Regression model to: {lr_path}")
    print(f"Saved LightGBM model to:              {lgb_path}")
    print("--- Model Training Pipeline Completed Successfully ---")


if __name__ == "__main__":
    run_training_pipeline()
