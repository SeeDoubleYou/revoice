"""Replacing and reading files that another ReVoice process may have open.

The app reads a job's files while the dub writes them. On Windows, replacing a file fails while
anyone has it open, and opening it fails while it is being replaced, so both wait a moment and retry.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

PATIENCE = 10.0         # seconds; the app holds these files open for milliseconds


def _retry(fn):
    end = time.monotonic() + PATIENCE
    while True:
        try:
            return fn()
        except PermissionError:
            if os.name != "nt" or time.monotonic() > end:
                raise
            time.sleep(0.01)


def replace(src: str | os.PathLike, dst: str | os.PathLike) -> None:
    """Put a finished file in its place. It is on the disk itself before it gets its name, so that
    after a power cut there is the old file or the new one, never an empty one."""
    def to_disk():
        with open(src, "r+b") as f:
            os.fsync(f.fileno())
    _retry(to_disk)
    _retry(lambda: os.replace(src, dst))


def write_text(path: str | os.PathLike, text: str) -> None:
    """Write aside, then rename: a stopped dub never leaves half a file."""
    aside = Path(f"{path}.part")
    aside.write_text(text, encoding="utf-8")
    replace(aside, path)


def read_text(path: str | os.PathLike) -> str:
    return _retry(lambda: Path(path).read_text(encoding="utf-8"))
