"""The dub script: the one document every stage reads and writes.

A script is a list of utterances (one spoken line each, from one speaker) plus the speakers. Every
stage adds its fields to it and saves it, so a run can resume after any stage, and a later review UI
can change one line and re-render only that line.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .atomic import read_text, replace


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Render:
    """One synthesized take of a line, already fitted to its slot."""

    path: str                 # WAV, relative to the job directory
    key: str                  # cache key: changes when text, voice or engine changes
    raw_duration: float       # what the TTS produced, before stretching
    duration: float           # after fitting
    stretch: float            # raw_duration / duration (1.0 = untouched, >1 = sped up)
    engine: str
    heard: float | None = None  # how much of it speech recognition understood, 0..1; None: not checked


@dataclass
class Utterance:
    id: str
    start: float
    end: float
    speaker: str
    text: str                                  # source-language transcript
    words: list[Word] = field(default_factory=list)
    kind: str = "speech"                       # speech | song | nonverbal
    hint: str | None = None                    # existing target-language subtitle for this span
    translation: str | None = None
    candidates: list[str] = field(default_factory=list)
    render: Render | None = None
    flags: list[str] = field(default_factory=list)   # reasons a human may want to listen
    locked: bool = False                       # set by review: never re-translate this line
    delivery: str = ""                         # how to play it, e.g. "annoyed, in a hurry"
    emotion: str = "original"                  # original | calmer | stronger, set by review
    take: int = 0                              # raised by review to record the same words again

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def dubbed(self) -> bool:
        return self.kind == "speech" and bool(self.translation)


@dataclass
class Speaker:
    id: str
    name: str                                  # "Speaker 1" until a character name is known
    kind: str = ""                             # man | woman | boy | girl, where the dialogue tells
    known: bool = False                        # met in an earlier part of the film
    voice_ref: str | None = None               # reference WAV for cloning, relative to job dir
    voice_ref_seconds: float = 0.0
    engine_voice_ids: dict[str, str] = field(default_factory=dict)  # e.g. ElevenLabs voice id
    words_per_second: float | None = None      # measured speech rate of the cloned voice


@dataclass
class Script:
    source_lang: str | None = None
    target_lang: str | None = None
    duration: float = 0.0
    utterances: list[Utterance] = field(default_factory=list)
    speakers: dict[str, Speaker] = field(default_factory=dict)
    glossary: dict[str, str] = field(default_factory=dict)  # names and terms kept consistent
    address: list[str] = field(default_factory=list)        # who says "je" to whom, and who "u"
    cast: bool = False                         # who says what was checked against the dialogue
    before: list[str] = field(default_factory=list)         # the last lines of the part before

    # ---- queries -------------------------------------------------------------------------------

    def speech(self) -> list[Utterance]:
        return [u for u in self.utterances if u.kind == "speech"]

    def speaker(self, speaker_id: str) -> Speaker:
        if speaker_id not in self.speakers:
            n = len(self.speakers) + 1
            self.speakers[speaker_id] = Speaker(id=speaker_id, name=f"Speaker {n}")
        return self.speakers[speaker_id]

    def gap_after(self, utt: Utterance) -> float:
        """Silence after a line until the next line starts (or the end of the title)."""
        later = [u.start for u in self.utterances if u.start >= utt.end - 1e-6 and u is not utt]
        nxt = min(later) if later else self.duration
        return max(0.0, nxt - utt.end)

    # ---- persistence ---------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Script":
        utts = []
        for u in data.get("utterances", []):
            u = dict(u)
            u["words"] = [Word(**w) for w in u.get("words", [])]
            u["render"] = Render(**u["render"]) if u.get("render") else None
            utts.append(Utterance(**_known(Utterance, u)))
        speakers = {k: Speaker(**_known(Speaker, v)) for k, v in data.get("speakers", {}).items()}
        rest = {k: v for k, v in data.items() if k not in ("utterances", "speakers")}
        return cls(utterances=utts, speakers=speakers, **_known(cls, rest))

    def save(self, path: str | os.PathLike) -> None:
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
        replace(tmp, path)   # atomic, so a crash never leaves half a script

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Script":
        return cls.from_dict(json.loads(read_text(path)))


def _known(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    """Drop keys a newer or older script version added, so old jobs still load."""
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}
