"""
Model Evaluation and Credit Risk Validation Module.
Computes Basel-standard metrics: ROC-AUC, Gini coefficient, PR-AUC, and classification metrics.
"""

import json
from pathlib import Path
from typing import Any
import joblib
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

from src.data.config_loader import AppConfig, load_config


class ModelEvaluator:
    """محاسبه متریک‌های ارزیابی ریسک اعتباری و اعتبارسنجی عملکرد مدل‌ها."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.target_col = config.schema_info.target_col
        self.id_col = config.schema_info.id_col

    def load_test_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """بارگذاری داده آزمون و جداسازی ویژگی‌ها از برچسب نکول."""
        feature_dir = Path(self.config.paths.feature_store)
        test_path = feature_dir / "test_features.parquet"

        if not test_path.exists():
            raise FileNotFoundError(f"Test features not found at {test_path}")

        test_df = pd.read_parquet(test_path)
        x_test = test_df.drop(columns=[self.target_col, self.id_col])
        y_test = test_df[self.target_col].astype(int)

        return x_test, y_test

    @staticmethod
    def calculate_metrics(y_true: pd.Series, y_pred: pd.Series, y_prob: pd.Series) -> dict[str, Any]:
        """
        محاسبه متریک‌های جامع آماری و بانکی.

        Args:
            y_true: مقادیر واقعی نکول (0 یا 1)
            y_pred: برچسب‌های پیش‌بینی‌شده با ترشلد 0.5
            y_prob: احتمالات پیش‌بینی‌شده برای نکول (کلاس 1)
        """
        roc_auc = float(roc_auc_score(y_true, y_prob))
        # فرمول ضریب جینی استاندارد بانکی: Gini = 2 * AUC - 1
        gini = float(2 * roc_auc - 1)
        pr_auc = float(average_precision_score(y_true, y_prob))

        conf_matrix = confusion_matrix(y_true, y_pred).tolist()
        report = classification_report(y_true, y_pred, output_dict=True)

        return {
            "roc_auc": round(roc_auc, 4),
            "gini_coefficient": round(gini, 4),
            "pr_auc": round(pr_auc, 4),
            "precision_default": round(report["1"]["precision"], 4),
            "recall_default": round(report["1"]["recall"], 4),
            "f1_default": round(report["1"]["f1-score"], 4),
            "confusion_matrix": {
                "true_negative": conf_matrix[0][0],
                "false_positive": conf_matrix[0][1],
                "false_negative": conf_matrix[1][0],
                "true_positive": conf_matrix[1][1],
            },
        }


def run_evaluation_pipeline() -> None:
    """اجرای فرآیند ارزیابی مقایسه‌ای مدل‌ها و ذخیره گزارش‌ها."""
    print("--- Starting Model Evaluation Pipeline ---")
    config = load_config()
    evaluator = ModelEvaluator(config)

    x_test, y_test = evaluator.load_test_data()
    models_dir = Path(config.paths.models_dir)

    lr_path = models_dir / "logistic_regression_baseline.joblib"
    lgb_path = models_dir / "lightgbm_model.joblib"

    lr_model = joblib.load(lr_path)
    lgb_model = joblib.load(lgb_path)

    # پیش‌بینی برای رگرسیون لجستیک
    lr_pred = lr_model.predict(x_test)
    lr_prob = lr_model.predict_proba(x_test)[:, 1]
    lr_metrics = evaluator.calculate_metrics(y_test, lr_pred, lr_prob)

    # پیش‌بینی برای LightGBM
    lgb_pred = lgb_model.predict(x_test)
    lgb_prob = lgb_model.predict_proba(x_test)[:, 1]
    lgb_metrics = evaluator.calculate_metrics(y_test, lgb_pred, lgb_prob)

    all_metrics = {
        "baseline_logistic_regression": lr_metrics,
        "challenger_lightgbm": lgb_metrics,
    }

    # چاپ خروجی مقایسه‌ای تمیز در کنسول
    print("\n================ MODEL PERFORMANCE COMPARISON ================")
    print(f"{'Metric':<25} | {'Logistic Regression':<20} | {'LightGBM':<15}")
    print("-" * 66)
    print(f"{'ROC-AUC Score':<25} | {lr_metrics['roc_auc']:<20} | {lgb_metrics['roc_auc']:<15}")
    print(f"{'Gini Coefficient':<25} | {lr_metrics['gini_coefficient']:<20} | {lgb_metrics['gini_coefficient']:<15}")
    print(f"{'PR-AUC':<25} | {lr_metrics['pr_auc']:<20} | {lgb_metrics['pr_auc']:<15}")
    print(f"{'Recall (Default / Class 1)':<25} | {lr_metrics['recall_default']:<20} | {lgb_metrics['recall_default']:<15}")
    print(f"{'Precision (Default)':<25} | {lr_metrics['precision_default']:<20} | {lgb_metrics['precision_default']:<15}")
    print(f"{'F1-Score (Default)':<25} | {lr_metrics['f1_default']:<20} | {lgb_metrics['f1_default']:<15}")
    print("==============================================================\n")

    # ذخیره در فایل json
    metrics_dir = Path(config.paths.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_file = metrics_dir / "evaluation_metrics.json"

    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4, ensure_ascii=False)

    print(f"Metrics persisted to: {out_file.resolve()}")
    print("--- Model Evaluation Pipeline Completed Successfully ---")


if __name__ == "__main__":
    run_evaluation_pipeline()
