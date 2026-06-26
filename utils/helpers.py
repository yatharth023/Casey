"""Tiny stateless helpers reused across the codebase."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable


def timestamp_now() -> str:
    """Return a filename-safe timestamp like ``20260624_142301``."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def slugify(text: str, max_length: int = 40) -> str:
    """Convert an arbitrary label into a filesystem-safe slug.

    Non-alphanumeric runs collapse to single underscores; the result is
    lower-cased and trimmed to ``max_length`` characters.
    """
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    if not cleaned:
        cleaned = "untitled"
    return cleaned[:max_length]


def truncate(text: str, limit: int = 200, suffix: str = "…") -> str:
    """Trim ``text`` to ``limit`` chars, appending ``suffix`` if truncation
    actually happened. Useful for log lines that must not blow up."""
    if len(text) <= limit:
        return text
    return text[: max(limit - len(suffix), 0)] + suffix


def first_non_empty(values: Iterable[str | None]) -> str | None:
    """Return the first value that is not ``None`` or whitespace-only."""
    for value in values:
        if value and value.strip():
            return value.strip()
    return None
