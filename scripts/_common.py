"""Общие мелочи для CLI-скриптов (кодировка консоли Windows и т. п.)."""

from __future__ import annotations

import sys


def setup_console() -> None:
    """Включить UTF-8 для stdout/stderr, чтобы русский текст не падал в Windows."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
