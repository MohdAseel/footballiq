"""Logging setup shared by all stages (level from the ``LOG_LEVEL`` environment variable)."""

from __future__ import annotations

import logging
import os

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s - %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    """Return a logger, configuring the root logger once per process."""
    global _configured
    if not _configured:
        level = os.environ.get("LOG_LEVEL", "INFO").upper()
        logging.basicConfig(level=level, format=_FORMAT)
        # Third-party libraries are noisy at INFO; keep their warnings only.
        for noisy in ("urllib3", "matplotlib", "alembic", "git", "filelock", "httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)
        _configured = True
    return logging.getLogger(name)
