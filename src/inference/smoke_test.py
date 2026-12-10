"""Smoke tests for the production credit risk predictor."""

from pathlib import Path

import pandas as pd

from src.data.config_loader import load_config
from src.inference.predict import CreditRiskPredictor


def main() -> None:
    """Test inference with a real customer record."""

    config = load_config()

    # Load original test dataset.
    test_path = (
        Path(config.paths.primary_data) / "test.parquet"
    )

    test_df = pd.read_parquet(test_path)

    target_col = config.schema_info.target_col
    id_col = config.schema_info.id_col

    # Select one customer and exclude target and ID.
    customer_data = (
        test_df.drop(columns=[target_col, id_col])
        .iloc[0]
        .to_dict()
    )

    # Initialize production predictor.
    predictor = CreditRiskPredictor()

    print("=" * 60)
    print("CREDIT RISK INFERENCE TEST")
    print("=" * 60)

    # Run prediction.
    result = predictor.predict(customer_data)

    print("\nCUSTOMER INPUT")
    print("-" * 60)

    for feature, value in customer_data.items():
        print(f"{feature:<35}: {value}")

    print("\nPREDICTION RESULT")
    print("-" * 60)

    for key, value in result.items():
        print(f"{key:<25}: {value}")

    # Test input validation.
    print("\nINPUT VALIDATION TEST")
    print("-" * 60)

    invalid_customer = customer_data.copy()

    missing_feature = next(iter(invalid_customer))
    invalid_customer.pop(missing_feature)

    try:
        predictor.predict(invalid_customer)

    except ValueError as error:
        print("Missing feature validation: PASSED")
        print(f"Expected error: {error}")

    else:
        raise AssertionError(
            "Input validation failed to detect a missing feature."
        )

    print("\n" + "=" * 60)
    print("ALL INFERENCE TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()