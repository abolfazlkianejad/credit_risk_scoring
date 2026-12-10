"""
Feature Engineering and Preprocessing Pipeline module.
Production-grade transformations and feature generation for Credit Risk Scoring.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data.config_loader import AppConfig, load_config


class FeaturePipelineBuilder:
    """ابزار مهندسی ویژگی‌های بانکی و ساخت پایپ‌لاین پیش‌پردازش."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.schema = config.schema_info

    @staticmethod
    def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        تولید فیچرهای مشتق‌شده بر اساس شاخص‌های ریسک اعتباری.
        ورودی: pd.DataFrame اولیه
        خروجی: pd.DataFrame به همراه ستون‌های محاسباتی جدید
        """
        df_out = df.copy()

        # ۱. مدیریت مقادیر صفر/منفی درآمد برای جلوگیری از تقسیم بر صفر (ZeroDivisionError)
        safe_income = np.where(df_out["person_income"] <= 0, 1.0, df_out["person_income"])
        df_out["loan_to_income_ratio"] = df_out["loan_amnt"] / safe_income

        # ۲. محاسبه نسبت وام به سال‌های سابقه کاری
        # برای سابقه کار صفر یا گم‌شده، مقدار پایه ۰.۵ سال در نظر گرفته می‌شود
        emp_len = df_out["person_emp_length"].fillna(0.5)
        safe_emp = np.where(emp_len <= 0, 0.5, emp_len)
        df_out["loan_per_emp_year"] = df_out["loan_amnt"] / safe_emp

        # ۳. شاخص هم‌افزایی بار ریسک (Risk Burden Index)
        df_out["risk_burden_index"] = df_out["loan_int_rate"] * df_out["loan_percent_income"]

        return df_out

    def build_preprocessor(self, num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
        """
        ایجاد ColumnTransformer برای تبدیل‌های استاندارد عددی و رشته‌ای.
        ورودی: لیست ستون‌های عددی و کتگوریکال
        خروجی: ColumnTransformer فیت‌نشده
        """
        num_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        cat_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("num", num_transformer, num_cols),
                ("cat", cat_transformer, cat_cols),
            ],
            remainder="drop",
        )


def run_feature_engineering() -> None:
    """اجرای کامل خط لوله مهندسی ویژگی و اعتبارسنجی ابعاد داده."""
    print("--- Starting Feature Engineering Pipeline ---")
    config = load_config()
    builder = FeaturePipelineBuilder(config)

    primary_dir = Path(config.paths.primary_data)
    train_path = primary_dir / "train.parquet"
    test_path = primary_dir / "test.parquet"

    print(f"Reading train split from: {train_path.resolve()}")
    print(f"Reading test split from: {test_path.resolve()}")

    if not train_path.exists():
        raise FileNotFoundError(f"Train split not found at: {train_path.resolve()}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found at: {test_path.resolve()}")

    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)

    print("Engineering domain features...")
    train_feat = builder.engineer_domain_features(train_df)
    test_feat = builder.engineer_domain_features(test_df)

    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # ستون‌های عددی جدید اضافه شده به لیست
    added_num_features = ["loan_to_income_ratio", "loan_per_emp_year", "risk_burden_index"]
    all_num_features = config.schema_info.numerical_features + added_num_features
    cat_features = config.schema_info.categorical_features

    print("Fitting ColumnTransformer on Train and transforming both sets...")
    preprocessor = builder.build_preprocessor(all_num_features, cat_features)

    # جلوگیری قطعی از نشت داده (Fit فقط روی Train)
    x_train_transformed = preprocessor.fit_transform(train_feat)
    x_test_transformed = preprocessor.transform(test_feat)

    # استخراج نام ستون‌های تولید شده پس از One-Hot Encoding
    cat_encoder = preprocessor.named_transformers_["cat"]["onehot"]
    encoded_cat_names = list(cat_encoder.get_feature_names_out(cat_features))
    feature_names = all_num_features + encoded_cat_names

    # ساخت دیتافریم نهایی همراه با کلید شناسه و تارگت
    x_train_proc = pd.DataFrame(x_train_transformed, columns=feature_names)
    x_train_proc[target_col] = train_feat[target_col].values
    x_train_proc[id_col] = train_feat[id_col].values

    x_test_proc = pd.DataFrame(x_test_transformed, columns=feature_names)
    x_test_proc[target_col] = test_feat[target_col].values
    x_test_proc[id_col] = test_feat[id_col].values

    # مسیرهای خروجی
    feature_store_dir = Path(config.paths.feature_store)
    feature_store_dir.mkdir(parents=True, exist_ok=True)
    models_dir = Path(config.paths.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    train_out_path = feature_store_dir / "train_features.parquet"
    test_out_path = feature_store_dir / "test_features.parquet"
    preprocessor_out_path = models_dir / "preprocessor.joblib"

    x_train_proc.to_parquet(train_out_path, engine="pyarrow", index=False)
    x_test_proc.to_parquet(test_out_path, engine="pyarrow", index=False)
    joblib.dump(preprocessor, preprocessor_out_path)

    print(f"Engineered Train features shape: {x_train_proc.shape}")
    print(f"Engineered Test features shape:  {x_test_proc.shape}")
    print(f"Persisted train features to:     {train_out_path}")
    print(f"Persisted test features to:      {test_out_path}")
    print(f"Persisted preprocessor model to: {preprocessor_out_path}")
    print("--- Feature Engineering Pipeline Completed Successfully ---")


if __name__ == "__main__":
    run_feature_engineering()
