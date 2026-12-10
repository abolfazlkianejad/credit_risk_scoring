"""Data ingestion, schema validation, and raw data generation module."""

from pathlib import Path
from typing import Tuple
import numpy as np
import pandas as pd
from src.data.config_loader import AppConfig, load_config


class RawDataIngestion:
    """Handles raw credit data ingestion and schema compliance."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize with validated application configuration.

        Args:
            config (AppConfig): Pydantic validated application config.
        """
        self.config = config
        self.schema = config.schema_info
        self.paths = config.paths
        self.random_state = config.project.random_state

    def generate_synthetic_bank_data(self, n_samples: int = 10000) -> pd.DataFrame:
        """Generate realistic synthetic credit scoring dataset conforming to schema.

        Args:
            n_samples (int): Number of loan applications to simulate. Default is 10000.

        Returns:
            pd.DataFrame: Simulated raw banking dataset.
        """
        np.random.seed(self.random_state)

        # 1. Customer IDs
        customer_ids = [f"CUST_{i:06d}" for i in range(1, n_samples + 1)]

        # 2. Numerical Features
        # Age: normal-like between 20 and 70
        age = np.random.normal(loc=35, scale=10, size=n_samples).astype(int)
        age = np.clip(age, 20, 75)

        # Employment Length (years): correlated with age
        emp_length = np.clip(np.random.exponential(scale=5, size=n_samples).astype(int), 0, age - 18)

        # Income: log-normal distribution (right-skewed realistic for salaries)
        income = np.random.lognormal(mean=10.8, sigma=0.6, size=n_samples).round(-2)
        income = np.clip(income, 12000, 500000)

        # Loan Amount: realistic distribution
        loan_amount = np.random.choice([3000, 5000, 10000, 15000, 20000, 25000, 35000], size=n_samples,
                                       p=[0.1, 0.2, 0.25, 0.2, 0.15, 0.07, 0.03])

        # Loan Interest Rate (%): roughly 5% to 23%
        int_rate = np.random.uniform(5.5, 22.5, size=n_samples).round(2)

        # Loan percent of income
        percent_income = (loan_amount / income).round(2)

        # Credit History Length (years): correlated with age
        cred_hist = np.clip((age - 21) // 2 + np.random.randint(-2, 3, size=n_samples), 1, 30)

        # 3. Categorical Features
        home_ownership = np.random.choice(["RENT", "OWN", "MORTGAGE", "OTHER"], size=n_samples, p=[0.5, 0.1, 0.38, 0.02])
        loan_intent = np.random.choice(["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
                                       size=n_samples, p=[0.18, 0.20, 0.17, 0.18, 0.11, 0.16])
        loan_grade = np.random.choice(["A", "B", "C", "D", "E", "F"], size=n_samples, p=[0.30, 0.35, 0.20, 0.10, 0.04, 0.01])
        prior_default = np.random.choice(["Y", "N"], size=n_samples, p=[0.15, 0.85])

        # 4. Target Calculation (Realistic Non-linear Risk Model + Noise)
        # Default probability increases with high debt-to-income, high interest rate, and prior defaults
        risk_score = (
            - 2.5
            + 4.0 * percent_income
            + 0.12 * (int_rate - 10)
            + 1.2 * (prior_default == "Y")
            + 0.6 * np.isin(loan_grade, ["D", "E", "F"])
            - 0.3 * (home_ownership == "OWN")
        )
        prob_default = 1 / (1 + np.exp(-risk_score))
        loan_status = (np.random.uniform(0, 1, size=n_samples) < prob_default).astype(int)

        df = pd.DataFrame({
            self.schema.id_col: customer_ids,
            "person_age": age,
            "person_income": income,
            "person_home_ownership": home_ownership,
            "person_emp_length": emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amount,
            "loan_int_rate": int_rate,
            "loan_status": loan_status,
            "loan_percent_income": percent_income,
            "cb_person_default_on_file": prior_default,
            "cb_person_cred_hist_length": cred_hist,
        })

        return df

    def validate_schema(self, df: pd.DataFrame) -> bool:
        """Validate if the incoming dataframe matches config schema.

        Args:
            df (pd.DataFrame): Dataframe to validate.

        Returns:
            bool: True if validation passes.

        Raises:
            ValueError: If expected columns are missing.
        """
        required_columns = set(
            [self.schema.id_col, self.schema.target_col]
            + self.schema.numerical_features
            + self.schema.categorical_features
        )
        missing_cols = required_columns - set(df.columns)
        if missing_cols:
            raise ValueError(f"Schema Validation Failed! Missing columns: {missing_cols}")
        return True

    def save_raw_and_intermediate(self, df: pd.DataFrame) -> Tuple[Path, Path]:
        """Save raw CSV and intermediate Parquet datasets based on config paths.

        Args:
            df (pd.DataFrame): Ingested dataframe.

        Returns:
            Tuple[Path, Path]: Saved paths for raw CSV and intermediate Parquet.
        """
        self.validate_schema(df)

        raw_path = Path(self.paths.raw_data)
        intermediate_path = Path(self.paths.intermediate_data)

        raw_path.parent.mkdir(parents=True, exist_ok=True)
        intermediate_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. Save raw CSV (Immutable archive)
        df.to_csv(raw_path, index=False)

        # 2. Save intermediate Parquet (Fast, typed loading for downstream tasks)
        df.to_parquet(intermediate_path, engine="pyarrow", index=False)

        return raw_path, intermediate_path


def main() -> None:
    """Execution pipeline for raw data ingestion."""
    # print("--- Starting Data Ingestion Pipeline ---")
    config = load_config()
    ingestion = RawDataIngestion(config=config)

    # print("Generating industry-standard credit risk simulation dataset...")
    df_raw = ingestion.generate_synthetic_bank_data(n_samples=15000)

    # print(f"Dataset generated. Shape: {df_raw.shape}")
    print(f"Target distribution (loan_status):\n{df_raw['loan_status'].value_counts(normalize=True)}")

    raw_path, intermediate_path = ingestion.save_raw_and_intermediate(df_raw)
    print(f"Raw data saved to: {raw_path}")
    print(f"Intermediate parquet saved to: {intermediate_path}")
    print("--- Data Ingestion Pipeline Completed Successfully ---")


if __name__ == "__main__":
    main()
