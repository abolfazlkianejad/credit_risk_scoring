"""Compare classification models using leakage-safe stratified CV."""

from pathlib import Path

import joblib
import lightgbm as lgb
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)

from src.data.config_loader import load_config
from src.features.build_features import FeaturePipelineBuilder


def main() -> None:
    config = load_config()
    builder = FeaturePipelineBuilder(config)

    random_state = config.project.random_state
    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # Load only training data. Original test set remains untouched.
    train_path = (
        Path(config.paths.primary_data) / "train.parquet"
    )
    train_df = pd.read_parquet(train_path)

    y = train_df[target_col].astype(int).reset_index(drop=True)

    X_raw = train_df.drop(
        columns=[target_col, id_col]
    ).reset_index(drop=True)

    # Deterministic domain feature engineering.
    X = builder.engineer_domain_features(X_raw)

    num_cols = [
        *config.schema_info.numerical_features,
        "loan_to_income_ratio",
        "loan_per_emp_year",
        "risk_burden_index",
    ]

    cat_cols = list(
        config.schema_info.categorical_features
    )

    # Load optimized model only to retrieve its hyperparameters.
    optimized_path = (
        Path(config.paths.models_dir)
        / "optimized_lightgbm_model.joblib"
    )

    optimized_model = joblib.load(optimized_path)
    optimized_params = optimized_model.get_params()

    models = {
        "Logistic Regression": LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        ),
        "Optimized LightGBM": lgb.LGBMClassifier(
            **optimized_params
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    all_results = []

    for model_name, model in models.items():

        print(f"\nEvaluating {model_name}...")

        fold_results = []

        for fold, (train_idx, val_idx) in enumerate(
            cv.split(X, y), start=1
        ):

            X_train = X.iloc[train_idx]
            X_val = X.iloc[val_idx]

            y_train = y.iloc[train_idx]
            y_val = y.iloc[val_idx]

            # Fit a fresh preprocessor on this fold only.
            preprocessor = builder.build_preprocessor(
                num_cols,
                cat_cols,
            )

            X_train_processed = preprocessor.fit_transform(
                X_train
            )

            X_val_processed = preprocessor.transform(
                X_val
            )

            # Create a fresh model for every fold.
            from sklearn.base import clone

            fold_model = clone(model)

            fold_model.fit(
                X_train_processed,
                y_train,
            )

            probabilities = fold_model.predict_proba(
                X_val_processed
            )[:, 1]

            predictions = (
                probabilities >= 0.5
            ).astype(int)

            metrics = {
                "ROC-AUC": roc_auc_score(
                    y_val, probabilities
                ),
                "PR-AUC": average_precision_score(
                    y_val, probabilities
                ),
                "F1": f1_score(
                    y_val, predictions,
                    zero_division=0,
                ),
                "Precision": precision_score(
                    y_val, predictions,
                    zero_division=0,
                ),
                "Recall": recall_score(
                    y_val, predictions,
                    zero_division=0,
                ),
            }

            fold_results.append(metrics)

            print(
                f"Fold {fold}: "
                f"ROC-AUC={metrics['ROC-AUC']:.4f} | "
                f"PR-AUC={metrics['PR-AUC']:.4f} | "
                f"F1={metrics['F1']:.4f}"
            )

        results_df = pd.DataFrame(fold_results)

        for metric in results_df.columns:

            mean_score = results_df[metric].mean()
            std_score = results_df[metric].std(ddof=1)

            all_results.append({
                "Model": model_name,
                "Metric": metric,
                "Mean": mean_score,
                "Std": std_score,
            })

    summary = pd.DataFrame(all_results)

    print("\n" + "=" * 75)
    print("CROSS VALIDATION SUMMARY")
    print("=" * 75)

    print(
        summary.to_string(
            index=False,
            formatters={
                "Mean": "{:.4f}".format,
                "Std": "{:.4f}".format,
            },
        )
    )

    output_dir = Path(config.paths.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cross_validation_results.csv"
    summary.to_csv(output_path, index=False)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()