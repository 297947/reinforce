"""Small standard-library logging setup used by smoke-test entry points."""

from __future__ import annotations

import logging
from pathlib import Path


def configure_logging(directory: str | Path, level: str = "INFO") -> logging.Logger:
    """Create the logging directory and return the package logger."""

    log_directory = Path(directory)
    log_directory.mkdir(parents=True, exist_ok=True)
    numeric_level = getattr(logging, level.upper(), None)
    if not isinstance(numeric_level, int):
        raise ValueError(f"invalid logging level: {level}")
    logger = logging.getLogger("acbr_siqn")
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
        )
        logger.addHandler(handler)
    return logger
