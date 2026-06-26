"""Logging setup for WebPilot.

The agent runs as a single async process but emits a high volume of
structured events. We attach both a rich console handler (pretty colours,
human-friendly) and a rotating file handler (machine-friendly) so a viva
demo looks good *and* a post-mortem is possible.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Final

from rich.logging import RichHandler

from utils.config import get_settings

_LOGGER_NAME: Final[str] = "webpilot"
_FILE_FORMAT: Final[str] = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
_DATE_FORMAT: Final[str] = "%Y-%m-%d %H:%M:%S"

_configured: bool = False


def setup_logging(log_dir: Path | None = None, level: str | None = None) -> logging.Logger:
    """Configure the root WebPilot logger exactly once.

    Calling this multiple times is safe — handlers are added on the first
    invocation only, so we do not duplicate log lines.

    Args:
        log_dir: Override for the log directory; falls back to settings.
        level:   Override for the log level; falls back to settings.

    Returns:
        The configured root logger ready for use.
    """
    global _configured

    settings = get_settings()
    target_dir = log_dir or settings.log_dir
    target_level = level or settings.log_level
    target_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(_LOGGER_NAME)
    logger.setLevel(target_level)

    if _configured:
        return logger

    # Console handler — pretty colour-coded output for human watchers.
    console_handler = RichHandler(
        rich_tracebacks=True,
        markup=False,
        show_path=False,
        log_time_format="[%H:%M:%S]",
    )
    console_handler.setLevel(target_level)

    # File handler — durable record for post-execution review.
    log_path = target_dir / "agent.log"
    file_handler = RotatingFileHandler(
        log_path,
        maxBytes=2_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)  # capture everything to disk
    file_handler.setFormatter(logging.Formatter(_FILE_FORMAT, _DATE_FORMAT))

    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    logger.propagate = False

    _configured = True
    logger.info("Logging initialised (level=%s, file=%s)", target_level, log_path)
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a namespaced child logger of the WebPilot root logger.

    Always call :func:`setup_logging` somewhere during application startup
    before relying on this — otherwise the logger has no handlers attached
    and emitted records will be dropped.
    """
    if not _configured:
        setup_logging()
    if name is None:
        return logging.getLogger(_LOGGER_NAME)
    return logging.getLogger(f"{_LOGGER_NAME}.{name}")
