"""Everything that touches ffmpeg: probing, audio decode/encode, subtitle extraction and muxing.

Audio inside ReVoice is a float32 numpy array shaped (samples, channels) at 48 kHz. ffmpeg does all
decoding and encoding, so any container or codec ffmpeg reads works as input.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .atomic import replace

SR = 48_000


class MediaError(RuntimeError):
    pass


def require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            raise MediaError(
                f"{tool} was not found. Install ffmpeg (https://ffmpeg.org/download.html, "
                "or `winget install ffmpeg`, `brew install ffmpeg`, `apt install ffmpeg`)."
            )


def run(cmd: list[str], *, input: bytes | None = None) -> bytes:
    proc = subprocess.run(cmd, input=input, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode("utf-8", "replace").strip().splitlines()[-8:]
        raise MediaError(f"{cmd[0]} failed:\n" + "\n".join(tail))
    return proc.stdout


# ---- probing -----------------------------------------------------------------------------------


@dataclass
class Stream:
    index: int
    kind: str                      # video | audio | subtitle | attachment | data
    codec: str
    language: str | None
    title: str | None
    channels: int = 0
    default: bool = False
    forced: bool = False
    hearing_impaired: bool = False


@dataclass
class MediaInfo:
    path: str
    duration: float
    container: str
    streams: list[Stream] = field(default_factory=list)

    def of(self, kind: str) -> list[Stream]:
        return [s for s in self.streams if s.kind == kind]

    @property
    def has_video(self) -> bool:
        return any(s.codec not in ("mjpeg", "png") for s in self.of("video"))


def probe(path: str | Path) -> MediaInfo:
    require_ffmpeg()
    out = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format",
                "-show_streams", str(path)])
    data = json.loads(out)
    streams = []
    for s in data.get("streams", []):
        tags = {k.lower(): v for k, v in (s.get("tags") or {}).items()}
        disp = s.get("disposition") or {}
        streams.append(Stream(
            index=s["index"], kind=s.get("codec_type", "data"), codec=s.get("codec_name", ""),
            language=tags.get("language"), title=tags.get("title"),
            channels=int(s.get("channels") or 0), default=bool(disp.get("default")),
            forced=bool(disp.get("forced")), hearing_impaired=bool(disp.get("hearing_impaired")),
        ))
    fmt = data.get("format", {})
    duration = float(fmt.get("duration") or 0.0)
    if not any(s.kind == "audio" for s in streams):
        raise MediaError(f"{path} has no audio track to dub.")
    return MediaInfo(path=str(path), duration=duration,
                     container=fmt.get("format_name", ""), streams=streams)


def pick_audio_stream(info: MediaInfo, prefer_lang: str | None = None) -> Stream:
    """The track to dub from: the requested language, else the default track, else the first."""
    audio = info.of("audio")
    if prefer_lang:
        from .languages import from_container_tag
        for s in audio:
            lang = from_container_tag(s.language)
            if lang and lang.code == prefer_lang:
                return s
    for s in audio:
        if s.default:
            return s
    return audio[0]


# ---- audio i/o ---------------------------------------------------------------------------------


def load_audio(path: str | Path, *, stream: int | None = None, channels: int = 2,
               sr: int = SR, start: float | None = None, end: float | None = None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if end is not None:
        cmd += ["-to", f"{end:.3f}"]
    cmd += ["-i", str(path)]
    if stream is not None:
        cmd += ["-map", f"0:{stream}"]
    else:
        cmd += ["-map", "0:a:0"]
    cmd += ["-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-"]
    raw = run(cmd)
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, channels).copy()


def save_audio(path: str | Path, audio: np.ndarray, sr: int = SR) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    codec = "flac" if path.suffix == ".flac" else "pcm_f32le"
    extra = ["-sample_fmt", "s32"] if codec == "flac" else []
    # Written aside: later runs take a file that is there for a finished one.
    aside = path.with_name(f"{path.stem}.part{path.suffix}")
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "f32le", "-ar", str(sr),
          "-ac", str(audio.shape[1]), "-i", "-", "-c:a", codec, *extra, str(aside)],
         input=audio.tobytes())
    replace(aside, path)
    return path


def duration_of(path: str | Path) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=nw=1:nk=1", str(path)])
    return float(out.strip() or 0)


# ---- loudness ----------------------------------------------------------------------------------


def measure_loudness(path: str | Path) -> dict[str, float]:
    """Integrated loudness (LUFS), true peak (dBTP) and loudness range (LU), via loudnorm."""
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostdin", "-i", str(path), "-af",
         "loudnorm=print_format=json", "-f", "null", "-"], capture_output=True, text=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    if not m:
        raise MediaError("could not measure loudness:\n" + proc.stderr[-800:])
    d = json.loads(m.group(0))
    return {"i": float(d["input_i"]), "tp": float(d["input_tp"]), "lra": float(d["input_lra"]),
            "thresh": float(d["input_thresh"]), "offset": float(d["target_offset"])}


def normalize_loudness(src: str | Path, dst: str | Path, *, target_i: float, target_tp: float,
                       target_lra: float = 20.0) -> dict[str, float]:
    """Two-pass ffmpeg loudnorm in linear mode, so dynamics are kept where possible."""
    m = measure_loudness(src)
    if m["i"] == float("-inf") or m["i"] < -70:
        shutil.copyfile(src, dst)
        return m
    af = (f"loudnorm=I={target_i}:TP={target_tp}:LRA={max(target_lra, m['lra'])}:"
          f"measured_I={m['i']}:measured_TP={m['tp']}:measured_LRA={m['lra']}:"
          f"measured_thresh={m['thresh']}:offset={m['offset']}:linear=true")
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-af", af,
          "-ar", str(SR), "-c:a", "pcm_f32le", str(dst)])
    return m


# ---- time stretch ------------------------------------------------------------------------------


_HAS_RUBBERBAND: bool | None = None


def has_rubberband() -> bool:
    global _HAS_RUBBERBAND
    if _HAS_RUBBERBAND is None:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
        _HAS_RUBBERBAND = " rubberband " in out.stdout
    return _HAS_RUBBERBAND


def time_stretch(src: str | Path, dst: str | Path, tempo: float) -> None:
    """Change speed without changing pitch. tempo > 1 makes it shorter.

    Uses ffmpeg's Rubber Band filter with formant preservation when ffmpeg was built with it (it
    runs as a separate process, which keeps Rubber Band's GPL out of ReVoice's code), else atempo.
    """
    if abs(tempo - 1.0) < 0.005:
        shutil.copyfile(src, dst)
        return
    if has_rubberband():
        af = f"rubberband=tempo={tempo:.4f}:formant=preserved:pitchq=quality:transients=smooth"
    else:
        af = f"atempo={tempo:.4f}"
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(src), "-af", af,
          "-ar", str(SR), "-c:a", "pcm_f32le", str(dst)])


# ---- subtitles ---------------------------------------------------------------------------------

TEXT_SUB_CODECS = {"subrip", "srt", "ass", "ssa", "mov_text", "webvtt", "text"}


def extract_subtitle(path: str | Path, stream: int, dst: str | Path) -> Path:
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(path), "-map", f"0:{stream}",
          "-c:s", "srt", str(dst)])
    return Path(dst)


# ---- output ------------------------------------------------------------------------------------

_KEEP_CONTAINERS = {".mkv", ".mp4", ".m4v", ".mov"}


def cut(src: str | Path, dst: str | Path, start: float, length: float | None) -> Path:
    """A part of a film as a file of its own: the picture and every audio track. Encoded again,
    because a copied picture can only start at a key frame, seconds away from the asked time."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    span = ["-ss", f"{start:.3f}"] + (["-t", f"{length:.3f}"] if length is not None else [])
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", *span, "-i", str(src),
          "-map", "0:V:0?", "-map", "0:a", "-map_chapters", "-1",
          "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
          "-c:a", "aac", "-b:a", "320k", str(dst)])
    return dst


def output_path_for(input_path: Path, lang_code: str, part: str = "") -> Path:
    """'Home Alone (1990).mkv' -> 'Home Alone (1990).nl.mkv' next to the input. `part` goes before
    the language: 'Home Alone (1990) 10m00s-12m00s.nl.mkv'."""
    ext = input_path.suffix.lower() if input_path.suffix.lower() in _KEEP_CONTAINERS else ".mkv"
    return input_path.with_name(f"{input_path.stem}{part}.{lang_code}{ext}")


def mux(*, video: str | Path, dub_audio: str | Path, out: str | Path, info: MediaInfo,
        lang_iso3: str, lang_name: str, srt: str | Path | None = None,
        keep_original_audio: bool = True, bitrate: str = "320k") -> Path:
    """Write the output file: picture copied untouched, dub as the default audio track, original
    audio tracks kept after it, translated subtitles added, existing subtitles kept where the
    container allows. Tagged as an AI dub."""
    out = Path(out)
    is_mp4 = out.suffix.lower() in (".mp4", ".m4v", ".mov")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-y", "-i", str(video), "-i", str(dub_audio)]
    if srt:
        cmd += ["-i", str(srt)]
    cmd += ["-map", "0:v?", "-map", "1:a:0"]
    if keep_original_audio:
        cmd += ["-map", "0:a"]
    if srt:
        cmd += ["-map", "2:s:0"]
    if not is_mp4:
        cmd += ["-map", "0:s?", "-map", "0:t?"]
    cmd += ["-c", "copy", "-c:a:0", "aac", "-b:a:0", bitrate]
    n_audio = 1 + (len(info.of("audio")) if keep_original_audio else 0)
    # Dub is the default track; originals stay selectable.
    cmd += ["-disposition:a:0", "default"]
    for i in range(1, n_audio):
        cmd += [f"-disposition:a:{i}", "0"]
    cmd += ["-metadata:s:a:0", f"language={lang_iso3}",
            "-metadata:s:a:0", f"title={lang_name} (ReVoice AI dub)",
            "-metadata", "comment=Contains an AI-generated dubbed audio track (ReVoice)."]
    if srt:
        sub_idx = 0  # our SRT is mapped first among subtitle outputs
        cmd += [f"-metadata:s:s:{sub_idx}", f"language={lang_iso3}",
                f"-metadata:s:s:{sub_idx}", f"title={lang_name} (ReVoice dub script)",
                f"-disposition:s:{sub_idx}", "0"]
        if is_mp4:
            cmd += ["-c:s", "mov_text"]
    if is_mp4:
        cmd += ["-movflags", "+faststart"]
    cmd += [str(out)]
    out.parent.mkdir(parents=True, exist_ok=True)
    run(cmd)
    return out
