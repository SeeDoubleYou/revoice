"""Clip manifests: one YAML per reference clip, listing the original, its dialogue lines and the dubs to score."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Segment:
    """One dialogue line as it appears on screen in the original."""

    id: str
    start: float
    end: float
    speaker: str
    target_text: str  # what the dub should say (the dub script), used as the ASR reference
    source_text: str = ""
    hint: str = ""  # existing subtitle in the target language, if any
    on_screen: bool = True  # is the speaker's face visible (lip-sync is only scored when it is)

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Dub:
    name: str
    audio: Path  # final mix of the dub
    dialogue: Path | None = None  # dub dialogue stem, strongly recommended
    video: Path | None = None  # lip-synced video, if the system edits the mouth; defaults to the original


@dataclass
class Clip:
    id: str
    root: Path
    source_lang: str
    target_lang: str
    video: Path | None
    original_audio: Path | None
    original_dialogue: Path | None
    segments: list[Segment]
    dubs: list[Dub]
    license: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def speakers(self) -> list[str]:
        return sorted({s.speaker for s in self.segments})


def _path(root: Path, value: str | None) -> Path | None:
    if not value:
        return None
    p = Path(value)
    return p if p.is_absolute() else (root / p)


_TS = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


def _ts(s: str) -> float:
    m = _TS.fullmatch(s.strip())
    if not m:
        raise ValueError(f"bad SRT timestamp {s!r}")
    h, mi, se, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(se) + int(ms.ljust(3, "0")[:3]) / 1000


def read_srt(path: Path) -> list[tuple[float, float, str]]:
    """Parse SRT (or simple WebVTT) cues into (start, end, text)."""
    text = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n")
    cues = []
    for block in re.split(r"\n\s*\n", text):
        lines = [ln for ln in block.strip().split("\n") if ln.strip()]
        for i, ln in enumerate(lines):
            if "-->" in ln:
                a, b = ln.split("-->")
                cues.append((_ts(a), _ts(b.split()[0]), " ".join(lines[i + 1:]).strip()))
                break
    return cues


def load_manifest(path: str | Path) -> Clip:
    path = Path(path)
    root = path.parent
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    segs = []
    for i, s in enumerate(data["segments"]):
        segs.append(Segment(
            id=str(s.get("id", i + 1)),
            start=float(s["start"]),
            end=float(s["end"]),
            speaker=str(s.get("speaker", "A")),
            target_text=s.get("target_text", ""),
            source_text=s.get("source_text", ""),
            hint=s.get("hint", ""),
            on_screen=bool(s.get("on_screen", True)),
        ))
    segs.sort(key=lambda s: s.start)
    dubs = [
        Dub(
            name=d["name"],
            audio=_path(root, d["audio"]),
            dialogue=_path(root, d.get("dialogue")),
            video=_path(root, d.get("video")),
        )
        for d in data.get("dubs", [])
    ]
    known = {"id", "source_lang", "target_lang", "video", "original_audio", "original_dialogue",
             "segments", "dubs", "license", "notes"}
    return Clip(
        id=data["id"],
        root=root,
        source_lang=data["source_lang"],
        target_lang=data["target_lang"],
        video=_path(root, data.get("video")),
        original_audio=_path(root, data.get("original_audio")) or _path(root, data.get("video")),
        original_dialogue=_path(root, data.get("original_dialogue")),
        segments=segs,
        dubs=dubs,
        license=data.get("license", ""),
        notes=data.get("notes", ""),
        extra={k: v for k, v in data.items() if k not in known},
    )
