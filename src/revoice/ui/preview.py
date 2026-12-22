"""Short clips for the player on the Done screen.

Browsers can't play most film files (MKV, HEVC, AC-3) or switch audio tracks, so the player asks for
20-second MP4 pieces, made on demand from the original picture and the chosen soundtrack. That plays
in every browser, starts within seconds, and needs no second copy of the film on disk.
"""

from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

from .. import media
from ..atomic import replace

CLIP_SECONDS = 20
KEEP = 60                       # clips kept per job, newest first
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def clip(job_dir: Path, video: Path, sound: Path, index: int, track: str) -> Path:
    """The MP4 for seconds [index*20, index*20+20) with `sound` under it."""
    version = int(sound.stat().st_mtime)            # a new mix gets new clips
    out = job_dir / "preview" / f"{track}-{version}-{index:05d}.mp4"
    with _locks_guard:
        lock = _locks.setdefault(str(out), threading.Lock())
    with lock:
        if out.exists():
            os.utime(out)
            return out
        out.parent.mkdir(exist_ok=True)
        start = str(index * CLIP_SECONDS)
        length = str(CLIP_SECONDS)
        part = out.with_suffix(".part.mp4")
        cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y",
               "-ss", start, "-t", length, "-i", str(video),
               "-ss", start, "-t", length, "-i", str(sound),
               "-map", "0:V:0?", "-map", "1:a:0", "-t", length,
               "-vf", "scale=-2:'min(540,ih)',format=yuv420p",
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "26",
               "-c:a", "aac", "-b:a", "160k", "-ac", "2",
               "-movflags", "+faststart", str(part)]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            part.unlink(missing_ok=True)
            raise media.MediaError(proc.stderr.decode("utf-8", "replace")[-400:])
        replace(part, out)
        _prune(out.parent)
    return out


def _prune(folder: Path) -> None:
    clips = sorted((p for p in folder.glob("*.mp4") if not p.name.endswith(".part.mp4")),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    for old in clips[KEEP:]:
        old.unlink(missing_ok=True)


def wav16(path: Path, start: float | None = None, end: float | None = None) -> bytes:
    """Audio as 16-bit WAV: ReVoice stores float WAV, which not every browser plays."""
    span = [] if start is None else ["-ss", f"{start:.3f}", "-to", f"{end:.3f}"]
    proc = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", *span, "-i", str(path),
                           "-c:a", "pcm_s16le", "-f", "wav", "-bitexact", "-"],
                          capture_output=True)
    if proc.returncode != 0:
        raise media.MediaError(proc.stderr.decode("utf-8", "replace")[-400:])
    # ffmpeg can't seek back in a pipe, so it leaves the two size fields open; fill them in.
    data = bytearray(proc.stdout)
    data[4:8] = (len(data) - 8).to_bytes(4, "little")
    at = data.find(b"data", 12)
    data[at + 4:at + 8] = (len(data) - at - 8).to_bytes(4, "little")
    return bytes(data)
