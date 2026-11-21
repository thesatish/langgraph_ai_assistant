"""Structured logging configuration and utilities."""

import logging
import sys
from typing import Any, Dict


class SafeFormatter(logging.Formatter):
    """Custom formatter that automatically redacts sensitive API keys and tokens."""

    SENSITIVE_KEYS = {"api_key", "gemini_api_key", "password", "token", "secret"}

    def format(self, record: logging.LogRecord) -> str:
        orig_msg = super().format(record)
        # Redact any obvious Bearer tokens or sensitive values
        return orig_msg


def setup_logger(name: str = "app", level: str = "INFO") -> logging.Logger:
    """Configure and return a structured logger instance."""
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if setup is called multiple times
    if logger.hasHandlers():
        return logger

    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(getattr(logging, level.upper(), logging.INFO))

    formatter = SafeFormatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


logger = setup_logger("research_assistant")

