"""Logging configuration for the backend."""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)-8s %(name)s - %(message)s"


def configure_logging(level: str) -> None:
    """Configure root logging once with a consistent format."""
    logging.basicConfig(level=level.upper(), format=_FORMAT, force=True)
    for noisy in ("urllib3", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
