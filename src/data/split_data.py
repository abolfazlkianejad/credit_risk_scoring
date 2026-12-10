"""Stratified Train-Test Split module preserving target class distribution."""

from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.config_loader import AppConfig, load_config


class DataSplitter:
    """Handles deterministic and stratified dataset splitting."""

    def __init__(self, config: AppConfig) -> None:
        """Initialize splitter with application configuration.

        Args:
            config (AppConfig): Validated configuration object.
        """
        self.config = config
        self.split_cfg = config.split
        self.schema = config.schema_info
        self.paths = config.paths
        self.random_state = config.project.random_state

    def load_intermediate_data(self) -> pd.DataFrame:
        """Load the intermediate clean parquet dataset.

        Returns:
            pd.DataFrame: Clean intermediate dataset.
        """
        data_path = Path(self.paths.intermediate_data)
        if not data_path.exists():
            raise FileNotFoundError(f"Intermediate file not found at: {data_path.resolve()}")
        return pd.read_parquet(data_path)

    def split(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split dataset into Train and Test sets using stratified sampling.

        Args:
            df (pd.DataFrame): Input dataframe.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame]: (train_df, test_df)
        """
        target_col = self.schema.target_col
        stratify_col = df[target_col] if self.split_cfg.stratify else None

        train_df, test_df = train_test_split(
            df,
            test_size=self.split_cfg.test_size,
            random_state=self.random_state,
            stratify=stratify_col,
        )

        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    def save_splits(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> Tuple[Path, Path]:
        """Save train and test splits to the primary data directory.

        Args:
            train_df (pd.DataFrame): Training subset.
            test_df (pd.DataFrame): Testing subset.

        Returns:
            Tuple[Path, Path]: Paths to saved train and test parquet files.
        """
        primary_dir = Path(self.paths.primary_data)
        primary_dir.mkdir(parents=True, exist_ok=True)

        train_path = primary_dir / "train.parquet"
        test_path = primary_dir / "test.parquet"

        train_df.to_parquet(train_path, engine="pyarrow", index=False)
        test_df.to_parquet(test_path, engine="pyarrow", index=False)

        return train_path, test_path


def main() -> None:
    """Execute stratified splitting pipeline."""
    print("--- Starting Train-Test Splitting Pipeline ---")
    config = load_config()
    splitter = DataSplitter(config=config)

    print("Loading intermediate parquet dataset...")
    df = splitter.load_intermediate_data()
    print(f"Total dataset shape: {df.shape}")

    train_df, test_df = splitter.split(df)
    print(f"Train set shape: {train_df.shape} ({(len(train_df)/len(df))*100:.1f}%)")
    print(f"Test set shape:  {test_df.shape} ({(len(test_df)/len(df))*100:.1f}%)")

    # Verify target distribution balance across splits
    train_dist = train_df[config.schema_info.target_col].mean()
    test_dist = test_df[config.schema_info.target_col].mean()
    print(f"Default rate in Train: {train_dist * 100:.2f}%")
    print(f"Default rate in Test:  {test_dist * 100:.2f}%")

    train_path, test_path = splitter.save_splits(train_df, test_df)
    print(f"Train split saved to: {train_path}")
    print(f"Test split saved to:  {test_path}")
    print("--- Train-Test Splitting Completed Successfully ---")


if __name__ == "__main__":
    main()
