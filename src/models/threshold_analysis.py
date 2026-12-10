"""Optimize classification threshold using out-of-fold predictions."""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from src.data.config_loader import load_config
from src.features.build_features import FeaturePipelineBuilder


def main() -> None:
    config = load_config()
    builder = FeaturePipelineBuilder(config)

    random_state = config.project.random_state
    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # Load training data only.
    train_path = Path(config.paths.primary_data) / "train.parquet"
    train_df = pd.read_parquet(train_path)

    y = train_df[target_col].astype(int).reset_index(drop=True)

    X_raw = train_df.drop(
        columns=[target_col, id_col]
    ).reset_index(drop=True)

    # Deterministic feature engineering.
    X = builder.engineer_domain_features(X_raw)

    num_cols = [
        *config.schema_info.numerical_features,
        "loan_to_income_ratio",
        "loan_per_emp_year",
        "risk_burden_index",
    ]

    cat_cols = list(config.schema_info.categorical_features)

    # Define the baseline model.
    model = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        random_state=random_state,
    )

    # Define 5-fold stratified cross-validation.
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=random_state,
    )

    # Store out-of-fold probabilities.
    oof_probabilities = np.zeros(len(X))

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):
        print(f"\nProcessing Fold {fold}...")

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]

        # Fit a fresh preprocessor on training data only.
        preprocessor = builder.build_preprocessor(
            num_cols,
            cat_cols,
        )

        X_train_processed = preprocessor.fit_transform(X_train)
        X_val_processed = preprocessor.transform(X_val)

        # Train a fresh model for this fold.
        fold_model = clone(model)

        fold_model.fit(
            X_train_processed,
            y_train,
        )

        # Generate probabilities for validation samples.
        probabilities = fold_model.predict_proba(
            X_val_processed
        )[:, 1]

        # Store probabilities at their original positions.
        oof_probabilities[val_idx] = probabilities

        print(f"Fold {fold} completed.")

    # Create a DataFrame containing actual labels and OOF probabilities.
    oof_df = pd.DataFrame({
        "actual": y,
        "probability": oof_probabilities,
    })

    # Save OOF predictions.
    output_dir = Path(config.paths.metrics_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "oof_predictions.csv"
    oof_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("OUT-OF-FOLD PREDICTIONS COMPLETED")
    print("=" * 60)

    print(f"Total samples: {len(oof_df)}")
    print(f"Probability range: {oof_probabilities.min():.4f} - {oof_probabilities.max():.4f}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()