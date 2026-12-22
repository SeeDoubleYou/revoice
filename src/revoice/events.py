"""Progress events. The CLI prints them; the browser app shows them on its Working screen.

The six user-facing steps match the app design: people see "Translating", not "stage 7 of 11".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

STEPS = [
    ("prepare", "Reading the file"),
    ("separate", "Separating voices from music and effects"),
    ("transcribe", "Listening to who says what"),
    ("translate", "Translating to fit the timing"),
    ("voice", "Recording the new voices"),
    ("mix", "Mixing and writing the file"),
]
STEP_INDEX = {key: i for i, (key, _) in enumerate(STEPS)}


@dataclass
class Event:
    step: str                     # one of STEPS
    label: str
    fraction: float               # progress within this step, 0..1
    overall: float                # progress of the whole job, 0..1
    message: str = ""
    kind: str = "progress"        # progress | info | warning | done | error
    eta_seconds: float | None = None
    data: dict = field(default_factory=dict)


# Rough share of total runtime per step on a GPU, used for the overall bar and ETA.
_WEIGHTS = {"prepare": 0.03, "separate": 0.17, "transcribe": 0.2, "translate": 0.1,
            "voice": 0.4, "mix": 0.1}

Listener = Callable[[Event], None]


class Progress:
    def __init__(self, listeners: list[Listener] | None = None):
        self.listeners = list(listeners or [])
        self.started = time.monotonic()
        self._last: dict[str, float] = {}
        self._skipped = 0.0     # share of the job an earlier run already did

    def skip(self, step: str, message: str) -> None:
        """Report a step an earlier run finished, and keep it out of the time estimate."""
        self.emit(step, 1.0, message)
        self._skipped += _WEIGHTS[step]
        self.started = time.monotonic()

    def emit(self, step: str, fraction: float, message: str = "", kind: str = "progress",
             **data) -> Event:
        fraction = max(0.0, min(1.0, fraction))
        self._last[step] = fraction
        done = sum(_WEIGHTS[k] for k, _ in STEPS[: STEP_INDEX[step]])
        overall = done + _WEIGHTS[step] * fraction
        elapsed = time.monotonic() - self.started
        here = overall - self._skipped      # what this run did itself
        eta = elapsed * (1 - overall) / here if here > 0.05 else None
        ev = Event(step=step, label=STEPS[STEP_INDEX[step]][1], fraction=fraction,
                   overall=overall, message=message, kind=kind, eta_seconds=eta, data=data)
        for fn in self.listeners:
            fn(ev)
        return ev

    def info(self, step: str, message: str, **data) -> None:
        self.emit(step, self._last.get(step, 0.0), message, kind="info", **data)

    def warn(self, step: str, message: str) -> None:
        self.emit(step, self._last.get(step, 0.0), message, kind="warning")
