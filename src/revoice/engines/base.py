"""Engine interfaces. Each pipeline stage talks to one of these, never to a model directly, so a
local model and a paid API are interchangeable per stage and per language."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from ..events import Progress
    from ..options import Options
    from ..script import Script, Speaker, Utterance


class EngineUnavailable(RuntimeError):
    """Raised when an engine cannot run here; the message says how to make it available."""


class OutOfCredits(RuntimeError):
    """A paid service refuses because the account is used up. The dub pauses: no other service takes
    over, no step is skipped, and it goes on from here once there are credits again."""

    WHERE = {"ElevenLabs": "https://elevenlabs.io/app/subscription",
             "AudioShake": "https://dashboard.audioshake.ai",
             "Claude": "https://platform.claude.com/spending/billing"}

    def __init__(self, service: str, detail: str = ""):
        super().__init__(f"{service} has no credits left for the next step, so the dub is paused. "
                         f"Everything so far is saved. Add credits, then continue."
                         + (f" ({service} said: {detail[:200]})" if detail else ""))
        self.service = service
        self.url = self.WHERE.get(service, "")


class Refused(RuntimeError):
    """A service will not speak certain words because of its rules. Sending them again changes nothing
    and can harm the account, so the dub stops until those lines have other words."""

    def __init__(self, service: str, lines: list, offset: float = 0.0, kept: bool = True):
        from ..options import format_time
        first, last = lines[0], lines[-1]
        which = f"line {first.id}" if len(lines) == 1 else f"lines {first.id} to {last.id}"
        super().__init__(
            f"{service} will not speak something in {which} (from {format_time(first.start + offset)}), "
            "because of its rules about content. Everything so far is saved. Give the harshest of "
            "these lines milder words, then continue"
            + ("; until then the same words are not sent again." if kept else "."))
        self.service = service
        self.lines = [u.id for u in lines]


@dataclass
class Context:
    options: "Options"
    job_dir: Path
    progress: "Progress"
    device: str = "cpu"

    def path(self, *parts: str) -> Path:
        p = self.job_dir.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


class Engine:
    name: ClassVar[str] = ""
    tier: ClassVar[str] = "standard"        # standard | premium | fallback
    description: ClassVar[str] = ""
    # Fallback engines work everywhere but lower quality; they are only auto-picked with a warning.

    @classmethod
    def check(cls, ctx: Context | None = None) -> str | None:
        """None if the engine can run here, else a one-line reason with the fix."""
        return None

    @classmethod
    def supports(cls, lang: str | None) -> bool:
        return True

    def __init__(self, ctx: Context):
        self.ctx = ctx


def env(name: str) -> str | None:
    v = os.environ.get(name)
    return v.strip() if v and v.strip() else None


def module_missing(module: str, extra: str) -> str | None:
    import importlib.util
    try:
        found = importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:     # parent package missing, e.g. "pyannote" for pyannote.audio
        found = False
    if not found:
        return f"needs `pip install 'revoice[{extra}]'` ({module} not installed)"
    return None


# ---- stage interfaces --------------------------------------------------------------------------


@dataclass
class Stems:
    dialogue: Path                 # speech and singing
    background: Path               # music and effects without voices


class Separator(Engine):
    def separate(self, mix: Path, out_dir: Path) -> Stems:
        raise NotImplementedError


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[tuple[str, float, float]] = field(default_factory=list)
    speaker: str | None = None


@dataclass
class Transcript:
    language: str | None
    segments: list[Segment]
    has_speakers: bool = False     # True when the engine already diarized


class Transcriber(Engine):
    labels_speakers = False         # True: also tells the voices apart

    def transcribe(self, dialogue: Path, language: str | None) -> Transcript:
        raise NotImplementedError


class Diarizer(Engine):
    def diarize(self, dialogue: Path) -> list[tuple[float, float, str]]:
        """Speaker turns as (start, end, speaker_id)."""
        raise NotImplementedError


@dataclass
class LineRequest:
    """One line to translate, with what the translator needs to make it fit."""

    id: str
    speaker: str
    source: str
    seconds: float                 # time available to say it
    hint: str | None = None


class Translator(Engine):
    def who_speaks(self, script) -> dict | None:
        """Check who says each line, from what is said: {"people": [{"name", "kind"}], "lines":
        [{"id", "who"}], "splits": [{"id", "parts": [{"who", "text"}]}]}. None: can't tell."""
        return None

    def translate(self, script: "Script", lines: list[LineRequest]) -> dict[str, list[str]]:
        """Candidate translations per line id, best first; several lengths where possible."""
        raise NotImplementedError

    def shorten(self, script: "Script", line: LineRequest, current: str, ratio: float) -> list[str]:
        """Shorter alternatives when `current` overran by `ratio` (e.g. 1.3 = 30 % too long)."""
        return []

    def name_speakers(self, script: "Script") -> dict[str, str]:
        """Character names for speaker ids, where the dialogue makes them clear."""
        return {}


class VoiceEngine(Engine):
    languages: ClassVar[set[str]] = set()
    local: ClassVar[bool] = False       # a take costs only time, so an unclear one is redone

    @classmethod
    def supports(cls, lang: str | None) -> bool:
        return lang in cls.languages

    def prepare_speaker(self, speaker: "Speaker", reference: Path) -> None:
        """Called once per speaker before synthesis, e.g. to create a cloned voice."""

    # Worth listening back to with speech recognition, to record unclear takes again.
    @property
    def checked(self) -> bool:
        return self.local

    # Who gets which voice depends on who else is in the film, also when they are silent now.
    casts = False

    def perform(self, lines: list["Utterance"]) -> None:
        """Called once with all lines, after the speakers. For engines that need to see them together."""

    def synthesize(self, text: str, speaker: "Speaker", utterance: "Utterance",
                   emotion_ref: Path | None, out: Path) -> Path:
        raise NotImplementedError

    def cache_tag(self) -> str:
        """Part of the render cache key: changes when settings that change the sound change."""
        return self.name
