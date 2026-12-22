#!/usr/bin/env python3
"""Builds the synthetic sample clip `synth_nl_en` that ships with the benchmark.

A drawn face speaks Dutch lines (speaker A, on screen) and a second voice answers off screen (speaker B).
We then make three English "dubs" that a dubbing system could plausibly produce, so the metrics have
something to separate:

  fitted_lipsync     matching voices, each line time-fitted to the original, mouth re-animated to the dub,
                     mixed to -23 LUFS                                  (what ReVoice should aim for)
  fitted_no_lipsync  same audio, but the original picture             (isolates the lip-sync metric)
  naive              wrong-gender voices, lines start late and overrun, mixed far too loud and clipping

Voices are eSpeak NG with MBROLA diphone voices, so it is a harness smoke test, not a quality reference.
Needs: espeak-ng, mbrola, mbrola-nl2, mbrola-nl3, mbrola-us1, mbrola-us2, ffmpeg, numpy, opencv.
Output is deterministic for a given eSpeak/MBROLA version.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SR = 48000
FPS = 25
W = H = 360
CLIP_LEN = 9.5
OUT = Path(__file__).resolve().parent / "synth_nl_en"

LINES = [
    # id, speaker, start, end, Dutch original, English dub script, English subtitle (translation hint)
    ("1", "A", 0.60, 3.00, "Ik heb de hele nacht op jouw bericht gewacht.",
     "I waited all night for your message.", "I waited the whole night for your message."),
    ("2", "B", 3.60, 5.30, "Sorry, mijn telefoon was leeg.",
     "Sorry, my phone was dead.", "Sorry, my phone's battery was empty."),
    ("3", "A", 5.90, 8.60, "Je had me vanochtend toch ook kunnen bellen?",
     "You could have called me this morning.", "You could have called me this morning too, right?"),
]

VOICES = {
    "original": {"A": ("mb-nl2", 150, 45), "B": ("mb-nl3", 160, 55)},
    "fitted": {"A": ("mb-us2", 150, 45), "B": ("mb-us1", 160, 55)},
    "naive": {"A": ("mb-us1", 120, 70), "B": ("mb-us2", 120, 30)},  # swapped genders, slow delivery
}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


def decode(path: Path) -> np.ndarray:
    out = run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]).stdout
    return np.frombuffer(out, np.float32).copy()


def write_audio(path: Path, x: np.ndarray):
    raw = np.clip(x, -1, 1).astype(np.float32).tobytes()
    run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
         "-sample_fmt", "s16", "-compression_level", "12", str(path)], input=raw)


def trim(x: np.ndarray, thr_db: float = -45) -> np.ndarray:
    hop = SR // 100
    e = np.array([np.sqrt(np.mean(x[i:i + hop] ** 2) + 1e-12) for i in range(0, len(x) - hop, hop)])
    on = np.where(20 * np.log10(e) > thr_db)[0]
    return x[on[0] * hop: (on[-1] + 1) * hop] if len(on) else x


def tts(text: str, voice: str, speed: int, pitch: int, tmp: Path) -> np.ndarray:
    wav = tmp / "tts.wav"
    run(["espeak-ng", "-v", voice, "-s", str(speed), "-p", str(pitch), "-w", str(wav), text])
    return trim(decode(wav))


def tempo(x: np.ndarray, factor: float, tmp: Path) -> np.ndarray:
    """Time-stretch by `factor` (>1 is faster) with ffmpeg atempo, keeping pitch."""
    if abs(factor - 1) < 0.01:
        return x
    src, dst = tmp / "in.wav", tmp / "out.wav"
    write_audio(src, x)
    chain, f = [], factor
    while f > 2.0:
        chain.append("atempo=2.0")
        f /= 2
    chain.append(f"atempo={f:.4f}")
    run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", ",".join(chain), str(dst)])
    return trim(decode(dst))


def place(track: np.ndarray, x: np.ndarray, start: float):
    a = int(start * SR)
    b = min(len(track), a + len(x))
    track[a:b] += x[: b - a]


def bed(seed: int = 7) -> np.ndarray:
    """Music-and-effects stand-in: room tone plus a quiet pad chord."""
    rng = np.random.default_rng(seed)
    n = int(CLIP_LEN * SR)
    brown = np.cumsum(rng.standard_normal(n))
    brown -= np.convolve(brown, np.ones(4801) / 4801, mode="same")
    brown /= np.max(np.abs(brown)) + 1e-9
    t = np.arange(n) / SR
    pad = sum(np.sin(2 * np.pi * f * t) for f in (110, 164.8, 220)) / 3
    fade = np.minimum(1, np.minimum(t, CLIP_LEN - t) / 0.5)
    return (0.02 * brown + 0.012 * pad * (0.6 + 0.4 * np.sin(2 * np.pi * 0.2 * t))) * fade


def lufs(x: np.ndarray, tmp: Path) -> float:
    p = tmp / "meas.wav"
    write_audio(p, x)
    err = subprocess.run(["ffmpeg", "-nostats", "-i", str(p), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    s = err[err.rfind("Summary:"):]
    return float(s.split("I:")[1].split("LUFS")[0])


def to_lufs(x: np.ndarray, target: float, tmp: Path) -> tuple[np.ndarray, float]:
    g = 10 ** ((target - lufs(x, tmp)) / 20)
    return x * g, g


def make_dialogue(kind: str, tmp: Path) -> tuple[np.ndarray, np.ndarray]:
    """Returns (full dialogue stem, speaker A only stem) for 'original', 'fitted' or 'naive'."""
    full = np.zeros(int(CLIP_LEN * SR))
    only_a = np.zeros_like(full)
    for lid, spk, start, end, nl, en, _ in LINES:
        voice, speed, pitch = VOICES[kind][spk]
        x = tts(nl if kind == "original" else en, voice, speed, pitch, tmp)
        dur = end - start
        if kind == "original":
            x = tempo(x, len(x) / SR / dur, tmp)  # the "actor" fills the line exactly
            offset = 0.0
        elif kind == "fitted":
            x = tempo(x, float(np.clip(len(x) / SR / (dur - 0.05), 0.65, 1.6)), tmp)
            offset = 0.02
        else:
            offset = 0.35  # late and never time-fitted: overruns
        x = x / (np.max(np.abs(x)) + 1e-9) * 0.5
        place(full, x, start + offset)
        if spk == "A":
            place(only_a, x, start + offset)
    return full, only_a


def mouth_track(only_a: np.ndarray) -> np.ndarray:
    """Mouth opening in pixels per video frame, driven by speaker A's voice envelope."""
    n = int(CLIP_LEN * FPS)
    half = int(0.02 * SR)
    db = np.full(n, -120.0)
    for k in range(n):
        c = int(k / FPS * SR)
        seg = only_a[max(0, c - half): c + half]
        if len(seg):
            db[k] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
    peak = np.percentile(db, 99)
    o = np.clip((db - (peak - 30)) / 30, 0, 1)
    o = np.convolve(o, [0.25, 0.5, 0.25], mode="same")
    return 18 * o


def draw_face(open_px: float, blink: bool):
    import cv2

    img = np.full((H, W, 3), (60, 70, 80), np.uint8)
    cv2.rectangle(img, (0, 300), (W, H), (50, 55, 62), -1)
    cv2.ellipse(img, (180, 190), (105, 140), 0, 0, 360, (140, 170, 215), -1)
    for x in (140, 220):
        if blink:
            cv2.line(img, (x - 20, 160), (x + 20, 160), (50, 40, 30), 3)
        else:
            cv2.ellipse(img, (x, 160), (20, 10), 0, 0, 360, (255, 255, 255), -1)
            cv2.circle(img, (x, 160), 7, (50, 40, 30), -1)
        cv2.line(img, (x - 22, 135), (x + 22, 132), (40, 50, 70), 5)
    cv2.line(img, (180, 170), (172, 215), (110, 135, 180), 3)
    cv2.line(img, (172, 215), (188, 217), (110, 135, 180), 3)
    o = int(round(open_px))
    cv2.ellipse(img, (180, 255), (34, 6 + o), 0, 0, 360, (60, 60, 150), -1)
    cv2.ellipse(img, (180, 255), (28, max(1, o)), 0, 0, 360, (30, 20, 40), -1)
    return cv2.GaussianBlur(img, (5, 5), 0)


def render_video(path: Path, mouth: np.ndarray, audio: Path, tmp: Path):
    import cv2

    raw = tmp / "frames.avi"
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    for k, o in enumerate(mouth):
        vw.write(draw_face(o, blink=(k % 87) in (40, 41)))
    vw.release()
    run(["ffmpeg", "-v", "error", "-y", "-i", str(raw), "-i", str(audio), "-c:v", "libx264", "-preset", "slow",
         "-crf", "30", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k", "-shortest", str(path)])


def srt(rows: list[tuple[float, float, str]]) -> str:
    def ts(t):
        ms = int(round(t * 1000))
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    return "\n".join(f"{i}\n{ts(a)} --> {ts(b)}\n{txt}\n" for i, (a, b, txt) in enumerate(rows, 1))


def main():
    for tool in ("espeak-ng", "ffmpeg"):
        if not shutil.which(tool):
            sys.exit(f"{tool} not found")
    OUT.mkdir(exist_ok=True)
    m_e = bed()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        stems = {k: make_dialogue(k, tmp) for k in ("original", "fitted", "naive")}

        # Original: the dialogue sits at the same level in every good mix (-23 LUFS overall).
        org_dlg, org_a = stems["original"]
        org_dlg, g = to_lufs(org_dlg, -26.0, tmp)
        org_a = org_a * g
        org_mix, _ = to_lufs(org_dlg + m_e, -23.0, tmp)
        write_audio(OUT / "original_dialogue.flac", org_dlg)
        write_audio(OUT / "original_mix.flac", org_mix)
        render_video(OUT / "original.mp4", mouth_track(org_a), OUT / "original_mix.flac", tmp)

        fit_dlg, fit_a = stems["fitted"]
        fit_dlg, g = to_lufs(fit_dlg, -26.0, tmp)
        fit_a = fit_a * g
        fit_mix, _ = to_lufs(fit_dlg + m_e, -23.0, tmp)
        write_audio(OUT / "dub_fitted_dialogue.flac", fit_dlg)
        write_audio(OUT / "dub_fitted_mix.flac", fit_mix)
        render_video(OUT / "dub_fitted_lipsync.mp4", mouth_track(fit_a), OUT / "dub_fitted_mix.flac", tmp)

        nv_dlg, _ = stems["naive"]
        nv_dlg, _ = to_lufs(nv_dlg, -18.0, tmp)  # voice pushed 8 LU over the original
        nv_mix, _ = to_lufs(nv_dlg + m_e, -12.0, tmp)
        nv_mix = np.clip(nv_mix, -0.999, 0.999)
        write_audio(OUT / "dub_naive_dialogue.flac", nv_dlg)
        write_audio(OUT / "dub_naive_mix.flac", nv_mix)

    (OUT / "original.nl.srt").write_text(srt([(s, e, nl) for _, _, s, e, nl, _, _ in LINES]))
    (OUT / "hints.en.srt").write_text(srt([(s, e, hint) for _, _, s, e, _, _, hint in LINES]))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
