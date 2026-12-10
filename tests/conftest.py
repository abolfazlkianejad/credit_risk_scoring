"""Shared test fixtures."""

from __future__ import annotations

from typing import Any

import pytest

from src.api.schemas import SAMPLE_CUSTOMER


@pytest.fixture
def sample_customer() -> dict[str, Any]:
    """Return a verified raw customer from the repository's test data."""

    return dict(SAMPLE_CUSTOMER)
