"""Options for a dub. Every field has a default, so `dub(file, "nl")` is a complete call.

The CLI flags and the browser UI's Advanced panel map one to one onto these fields, so a power-user
control is a new field here plus a widget, never a pipeline change.
"""

from __future__ import annotations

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


@dataclass
class Options:
    target_lang: str = "nl"
    source_lang: str | None = None            # None: detect
    subs: list[str] = field(default_factory=list)   # extra subtitle files to use as hints
    quality: str = "standard"                 # standard (local or cheap engines) | premium (paid APIs)
    output: str | None = None                 # None: next to the input as "<name>.<lang>.<ext>"
    loudness: str = "match"
    lipsync: str = "off"                      # off | closeups (not in this milestone)
    songs: str = "keep"                       # keep: original songs stay; the singing stem is stored
    keep_original_audio: bool = True
    device: str = "auto"                      # auto | cuda | cpu | mps
    work_dir: str | None = None               # None: ~/.revoice/jobs/<name>-<hash>
    # Per-stage engine choice; "auto" picks the best available for the quality tier and language.
    separator: str = "auto"
    transcriber: str = "auto"
    diarizer: str = "auto"
    translator: str = "auto"
    voice: str = "auto"
    # Timing fit: how far a rendered line may be sped up or slowed down before it is re-translated.
    max_speedup: float = 1.12
    max_slowdown: float = 0.92
    max_retranslate: int = 2
    write_benchmark_manifest: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.quality not in ("standard", "premium"):
            raise ValueError("quality must be 'standard' or 'premium'")
        if self.loudness not in LOUDNESS_PRESETS:
            raise ValueError(f"loudness must be one of {', '.join(LOUDNESS_PRESETS)}")
        if self.lipsync not in ("off", "closeups"):
            raise ValueError("lipsync must be 'off' or 'closeups'")
        if self.songs != "keep":
            raise ValueError("only songs='keep' is supported in this version")
        for s in self.subs:
            if not Path(s).is_file():
                raise ValueError(f"subtitle file not found: {s}")
