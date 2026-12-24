"""Subtitle files: reading, writing, finding them, and lining them up with the script.

Subtitles play two roles. Target-language subtitles are translation hints. Source-language subtitles
(captions, SDH) fix ASR mistakes on names and slang, and can stand in for ASR altogether.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path

from .languages import from_container_tag, resolve
from .media import TEXT_SUB_CODECS, MediaInfo, extract_subtitle


@dataclass
class Cue:
    start: float
    end: float
    text: str


_TIME = r"(\d+):(\d{2}):(\d{2})[,.](\d{1,3})"
_CUE = re.compile(_TIME + r"\s*-->\s*" + _TIME)
_TAGS = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_SDH = re.compile(r"\[[^\]]*\]|\([A-Z][A-Z ]+\)|^[A-Z][A-Z .'-]+:\s*", re.M)  # [DOOR SLAMS], KEVIN:


def _secs(h: str, m: str, s: str, ms: str) -> float:
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


def parse_srt(text: str) -> list[Cue]:
    cues: list[Cue] = []
    blocks = re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("﻿", "").strip())
    for block in blocks:
        lines = block.strip().split("\n")
        for i, line in enumerate(lines):
            m = _CUE.search(line)
            if m:
                g = m.groups()
                body = " ".join(lines[i + 1:])
                body = html.unescape(_TAGS.sub("", body)).strip()
                body = re.sub(r"\s+", " ", body.replace(" - ", " ").lstrip("- "))
                if body:
                    cues.append(Cue(_secs(*g[:4]), _secs(*g[4:]), body))
                break
    return sorted(cues, key=lambda c: c.start)


def read_srt(path: str | Path) -> list[Cue]:
    raw = Path(path).read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return parse_srt(raw.decode(enc))
        except UnicodeDecodeError:
            continue
    return []


def strip_sdh(text: str) -> str:
    """Remove sound descriptions and speaker labels from captions."""
    return re.sub(r"\s+", " ", _SDH.sub("", text)).strip()


def _fmt(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: str | Path) -> Path:
    out = []
    for i, c in enumerate(cues, 1):
        out.append(f"{i}\n{_fmt(c.start)} --> {_fmt(c.end)}\n{c.text}\n")
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return Path(path)


def cut_cues(cues: list[Cue], start: float, end: float) -> list[Cue]:
    """The cues between start and end, timed from start."""
    return [Cue(max(c.start, start) - start, min(c.end, end) - start, c.text)
            for c in cues if c.end > start and c.start < end]


# ---- finding subtitles -------------------------------------------------------------------------


def _lang_from_filename(path: Path, video: Path) -> str | None:
    """'Movie.nl.srt', 'Movie.Dutch.srt', 'Movie.en.sdh.srt' -> language code."""
    rest = path.name[len(video.stem):] if path.name.startswith(video.stem) else path.name
    for part in reversed([p for p in re.split(r"[._\- ]", rest) if p and p.lower() != "srt"]):
        try:
            return resolve(part).code
        except ValueError:
            continue
    return None


def find_subtitles(video: Path, info: MediaInfo, workdir: Path,
                   ignore: str | None = None) -> dict[str, Path]:
    """All text subtitles we can use, keyed by language code. Sidecar files win over embedded
    tracks; full subtitles win over forced-only tracks."""
    found: dict[str, Path] = {}
    for sidecar in sorted(video.parent.glob(f"{glob_escape(video.stem)}*.srt")):
        if str(sidecar) == ignore:
            continue
        lang = _lang_from_filename(sidecar, video)
        if lang and lang not in found:
            found[lang] = sidecar
    subs = sorted(info.of("subtitle"), key=lambda s: (s.forced, s.hearing_impaired))
    for s in subs:
        lang = from_container_tag(s.language)
        if not lang or lang.code in found or s.codec not in TEXT_SUB_CODECS or s.forced:
            continue
        dst = workdir / f"embedded.{s.index}.{lang.code}.srt"
        try:
            found[lang.code] = extract_subtitle(video, s.index, dst)
        except Exception:
            continue
    return found


def glob_escape(s: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", s)


# ---- alignment ---------------------------------------------------------------------------------


def overlapping_text(cues: list[Cue], start: float, end: float, min_overlap: float = 0.3) -> str:
    """Text of the cues that overlap [start, end] by at least min_overlap of the cue or the span."""
    parts = []
    for c in cues:
        ov = min(end, c.end) - max(start, c.start)
        if ov <= 0:
            continue
        if ov >= min_overlap * min(c.end - c.start, end - start):
            parts.append(c.text)
    # Subtitle cues often span two utterances; de-duplicate repeated text.
    seen: list[str] = []
    for p in parts:
        if p not in seen:
            seen.append(p)
    return " ".join(seen)
