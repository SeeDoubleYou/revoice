"""Audio loading and small signal helpers. ffmpeg does all decoding, so any audio or video file works."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np

SR = 16000


def require_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg is required but was not found on PATH")
    return exe


def load_audio(path: str | Path, sr: int = SR, mono: bool = True) -> np.ndarray:
    """Decode any media file to float32 in [-1, 1]. Mono gives shape (n,), stereo (n, channels)."""
    cmd = [require_ffmpeg(), "-v", "error", "-nostdin", "-i", str(path), "-vn"]
    if mono:
        cmd += ["-ac", "1"]
    cmd += ["-ar", str(sr), "-f", "f32le", "-"]
    out = subprocess.run(cmd, capture_output=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {path}: {out.stderr.decode(errors='replace').strip()}")
    x = np.frombuffer(out.stdout, dtype=np.float32).copy()
    if not mono:
        ch = probe_channels(path)
        x = x.reshape(-1, ch)
    return x


def probe_channels(path: str | Path) -> int:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
         "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=False,
    )
    try:
        return int(out.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 1


def slice_seconds(x: np.ndarray, start: float, end: float, sr: int = SR) -> np.ndarray:
    a = max(0, int(round(start * sr)))
    b = min(len(x), int(round(end * sr)))
    return x[a:b] if b > a else x[:0]


def frame_rms_db(x: np.ndarray, sr: int = SR, hop: float = 0.01, win: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Short-time RMS in dBFS. Returns (times_of_frame_centres, db)."""
    h = int(hop * sr)
    w = int(win * sr)
    if len(x) < w:
        x = np.pad(x, (0, w - len(x)))
    n = 1 + (len(x) - w) // h
    idx = np.arange(w)[None, :] + h * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    t = (np.arange(n) * h + w / 2) / sr
    return t, 20 * np.log10(rms + 1e-12)
