"""One worker per dub: the app, the command line and an agent never write the same job folder at once.

The system lets go of the lock when the process that holds it ends, however it ends, so nothing is
left behind after a power cut."""

from __future__ import annotations

import os
import time
from pathlib import Path


class Busy(RuntimeError):
    """Something else is working on this dub."""

    def __init__(self) -> None:
        super().__init__("Something else is working on this dub right now (the app, or a command in "
                         "another window). Wait until it is done, or pause it there first.")


def _take(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


class JobLock:
    """`with lock:` holds it; within one of these it can be taken again."""

    def __init__(self, folder: Path):
        self.path = folder / "busy.lock"
        self._file, self._depth = None, 0

    def __enter__(self) -> "JobLock":
        if self._depth == 0:
            f = open(self.path, "a+b")
            for _ in range(20):         # `is_busy` holds it for a blink
                if _take(f):
                    break
                time.sleep(0.05)
            else:
                f.close()
                raise Busy()
            self._file = f
        self._depth += 1
        return self

    def __exit__(self, *exc) -> None:
        self._depth -= 1
        if self._depth == 0:
            self._file.close()          # closing lets go of it
            self._file = None


def is_busy(folder: Path) -> bool:
    """Whether some process is working on the dub in `folder`."""
    path = folder / "busy.lock"
    if not path.exists():
        return False
    try:
        with open(path, "a+b") as f:
            return not _take(f)
    except OSError:
        return True
