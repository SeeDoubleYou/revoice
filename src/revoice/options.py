"""Options for a dub. Every field has a default, so `dub(file, "nl")` is a complete call.

The CLI flags and the browser UI's Advanced panel map one to one onto these fields, so a power-user
control is a new field here plus a widget, never a pipeline change.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Delivery loudness presets: integrated loudness (LUFS) and true peak (dBTP).
LOUDNESS_PRESETS: dict[str, tuple[float, float] | None] = {
    "match": None,            # same programme loudness as the original track (default)
    "ebu": (-23.0, -1.0),     # EBU R128, European broadcast
    "atsc": (-24.0, -2.0),    # ATSC A/85, US broadcast
    "home": (-18.0, -1.0),    # personal files, laptops, TVs without night mode
    "web": (-16.0, -1.0),     # web clips, phones
}


def parse_time(value: str | float | None) -> float | None:
    """Seconds from '1:02:30', '2:00', '90' or a number; None when empty."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = value.strip()
    if not re.fullmatch(r"(\d+:)?(\d+:)?\d+([.,]\d+)?", text):
        raise ValueError(f"'{value}' is not a time. Write it like 1:02:30, 2:00 or 90 (seconds).")
    seconds = 0.0
    for part in text.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def format_time(seconds: float) -> str:
    h, rest = divmod(int(seconds), 3600)
    return f"{h}:{rest // 60:02d}:{rest % 60:02d}" if h else f"{rest // 60}:{rest % 60:02d}"


@dataclass
class Options:
    target_lang: str = "nl"
    source_lang: str | None = None            # None: detect
    subs: list[str] = field(default_factory=list)   # extra subtitle files to use as hints
    start: float | None = None                # dub only a part: where it starts, in seconds ...
    length: float | None = None               # ... and how long it is (None: to the end)
    after: str | None = None                  # the job (folder name) of the part this one follows
    quality: str = "standard"                 # standard (local or cheap engines) | premium (paid APIs)
    output: str | None = None                 # None: next to the input as "<name>.<lang>.<ext>"
    loudness: str = "match"
    echo: str = "match"                       # of the room, on new voices: match (the original) | less | none
    lipsync: str = "off"                      # off | closeups (not in this milestone)
    songs: str = "keep"                       # keep: original songs stay; the singing stem is stored
    keep_original_audio: bool = True
    device: str = "auto"                      # auto | cuda | cpu | mps
    work_dir: str | None = None               # None: ~/.revoice/jobs/<name>-<hash>
    audioshake_minutes: float = 20.0          # separator "mixed": at most this much of the film is paid for
    # Per-stage engine choice; "auto" picks the best available for the quality tier and language.
    separator: str = "auto"
    transcriber: str = "auto"
    diarizer: str = "auto"
    translator: str = "auto"
    voice: str = "auto"
    # Timing fit: how far a rendered line may be sped up or slowed down before it is re-translated.
    max_speedup: float = 1.2
    max_slowdown: float = 0.92
    max_retranslate: int = 2
    write_benchmark_manifest: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def is_part(self) -> bool:
        return self.start is not None or self.length is not None

    def validate(self) -> None:
        self.start, self.length = parse_time(self.start) or None, parse_time(self.length)
        if self.start is not None and self.start < 0:
            raise ValueError("the start time can't be negative")
        if self.length is not None and self.length < 1:
            raise ValueError("the length must be at least 1 second")
        self.audioshake_minutes = float(self.audioshake_minutes)
        if self.audioshake_minutes <= 0:
            raise ValueError("the minutes for AudioShake must be more than 0; to pay nothing, choose "
                             "the separator 'demucs'")
        if self.quality not in ("standard", "premium"):
            raise ValueError("quality must be 'standard' or 'premium'")
        if self.loudness not in LOUDNESS_PRESETS:
            raise ValueError(f"loudness must be one of {', '.join(LOUDNESS_PRESETS)}")
        if self.echo not in ("match", "less", "none"):
            raise ValueError("echo must be 'match', 'less' or 'none'")
        if self.lipsync not in ("off", "closeups"):
            raise ValueError("lipsync must be 'off' or 'closeups'")
        if self.songs != "keep":
            raise ValueError("only songs='keep' is supported in this version")
        for s in self.subs:
            if not Path(s).is_file():
                raise ValueError(f"subtitle file not found: {s}")
