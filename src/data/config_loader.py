"""Configuration loader and schema validator using Pydantic v2."""

from pathlib import Path
from typing import List
import yaml
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ProjectConfig(BaseModel):
    name: str
    version: str
    random_state: int = Field(default=42, ge=0)


class PathsConfig(BaseModel):
    raw_data: Path
    intermediate_data: Path
    primary_data: Path
    feature_store: Path
    models_dir: Path
    metrics_dir: Path


class SchemaConfig(BaseModel):
    target_col: str
    id_col: str
    numerical_features: List[str]
    categorical_features: List[str]


class SplitConfig(BaseModel):
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    stratify: bool = True
    validation_size: float = Field(default=0.1, gt=0.0, lt=1.0)


class AppConfig(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    schema_info: SchemaConfig = Field(alias="schema")
    split: SplitConfig


def load_config(config_path: str | Path = "config/config.yaml") -> AppConfig:
    """Load and validate configuration from YAML file.

    Relative paths are resolved against the current working directory first
    (preserving existing behavior), then against the project root. This keeps
    inference and CLI tools usable from outside the repository root without
    requiring machine-specific absolute paths.

    Args:
        config_path: Relative or absolute path to config.yaml.

    Returns:
        Validated strongly-typed configuration object.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValidationError: If schema, types, or constraints do not match.
    """
    path = Path(config_path)

    if not path.is_absolute():
        cwd_path = path
        if cwd_path.is_file():
            path = cwd_path
        else:
            path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found at: {path.resolve()}")

    with open(path, "r", encoding="utf-8") as f:
        raw_dict = yaml.safe_load(f)

    return AppConfig.model_validate(raw_dict)
