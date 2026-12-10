"""Logging configuration for professional, privacy-safe API logs."""

from __future__ import annotations

import logging
import os


def configure_logging() -> None:
    """Configure root logging once; never log request bodies or secrets."""

    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    logging.getLogger().setLevel(level)
