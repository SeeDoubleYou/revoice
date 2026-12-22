"""Lip-sync error: does the on-screen mouth move with the dubbed voice?

A dependency-light stand-in for SyncNet's LSE-D/LSE-C (whose weights are not freely redistributable):

1. MediaPipe Face Landmarker tracks the inner-lip gap per frame, divided by face height (mouth openness).
2. The dub voice envelope (speech-band RMS, in dB) is sampled at the same frame times.
3. Over the on-screen lines only, we correlate openness with the envelope at audio shifts of +-0.5 s:
     audio_delay_ms   shift with the best correlation (positive: the voice comes after the mouth)
     corr_at_zero     correlation with no shift; the headline lip-sync score, higher is better
     confidence       best correlation minus the median over all shifts (as SyncNet's LSE-C)
4. mismatch_rate: share of on-screen frames where the mouth is open while the voice is silent or the
   other way round. This is what viewers notice as "flapping lips".

Assumes the largest face in frame belongs to the speaker of on-screen lines. Run the same metric on the
original audio and video (reported as the reference row) to see what a perfect score looks like for a clip.
"""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

from ..audio import SR
from ..manifest import Clip, Dub
from ..vad import activity_mask, detect_speech, speech_band
from . import Check, MetricResult, r, skipped

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MAX_SHIFT_S = 0.5
WINDOW_PAD_S = 0.3
UPPER_LIP, LOWER_LIP, FOREHEAD, CHIN = 13, 14, 10, 152

_TRACKS: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}


def model_path() -> Path:
    p = os.environ.get("REVOICE_FACE_LANDMARKER")
    if p:
        return Path(p)
    p = Path.home() / ".cache" / "revoice_bench" / "face_landmarker.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MODEL_URL, p)
    return p


def track_mouth(video: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (frame_times_s, openness or NaN where no face, fps). Cached per video."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    key = str(Path(video).resolve())
    if key in _TRACKS:
        return _TRACKS[key]
    import cv2  # type: ignore
    import mediapipe as mp  # type: ignore
    from mediapipe.tasks.python import BaseOptions, vision  # type: ignore

    opts = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path())),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=4,
    )
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    times, vals = [], []
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = i / fps
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            out = lm.detect_for_video(img, int(round(t * 1000)))
            v = np.nan
            if out.face_landmarks:
                h, w = frame.shape[:2]

                def pt(L, k):
                    return np.array([L[k].x * w, L[k].y * h])

                # the largest face (by forehead-chin distance) is taken to be the speaker
                face = max(out.face_landmarks, key=lambda L: np.linalg.norm(pt(L, FOREHEAD) - pt(L, CHIN)))
                height = np.linalg.norm(pt(face, FOREHEAD) - pt(face, CHIN))
                v = np.linalg.norm(pt(face, UPPER_LIP) - pt(face, LOWER_LIP)) / max(height, 1e-6)
            times.append(t)
            vals.append(v)
            i += 1
    cap.release()
    _TRACKS[key] = (np.array(times), np.array(vals, dtype=float), float(fps))
    return _TRACKS[key]


def voice_envelope(x: np.ndarray, times: np.ndarray, win: float = 0.04) -> np.ndarray:
    y = speech_band(x, SR)
    half = int(win * SR / 2)
    env = np.empty(len(times))
    for k, t in enumerate(times):
        c = int(t * SR)
        seg = y[max(0, c - half): c + half]
        env[k] = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-6) if len(seg) else -120.0
    hi = np.percentile(env, 99)
    return np.clip(env, hi - 40, hi)  # 40 dB of range is plenty for articulation


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def sync_scores(times, mouth, env, speech_mask, window_mask, fps) -> dict:
    valid = window_mask & ~np.isnan(mouth)
    if valid.sum() < fps:  # under a second of usable on-screen frames
        return {}
    max_k = int(round(MAX_SHIFT_S * fps))
    n = len(times)
    corrs = {}
    for k in range(-max_k, max_k + 1):
        idx = np.arange(n)
        j = idx + k  # env sample k frames later lines up with mouth at idx: voice delayed by k frames
        ok = valid & (j >= 0) & (j < n)
        corrs[k] = _pearson(mouth[ok], env[j[ok]])
    finite = {k: c for k, c in corrs.items() if np.isfinite(c)}
    if not finite:
        return {}
    best_k = max(finite, key=finite.get)
    c0 = corrs.get(0, float("nan"))

    m = mouth[valid]
    closed, wide = np.percentile(m, 10), np.percentile(m, 90)
    mouth_active = mouth > closed + 0.25 * (wide - closed)
    mismatch = float(np.mean(mouth_active[valid] != speech_mask[valid]))
    return {
        "audio_delay_ms": r(best_k * 1000 / fps, 0),
        "corr_at_zero": r(c0),
        "best_corr": r(finite[best_k]),
        "confidence": r(finite[best_k] - float(np.median(list(finite.values())))),
        "mismatch_rate": r(mismatch),
        "frames_scored": int(valid.sum()),
    }


def score(clip: Clip, video: Path, audio: Path, ctx: dict) -> dict:
    times, mouth, fps = track_mouth(video)
    x = ctx["load"](audio)
    env = voice_envelope(x, times)
    speech = activity_mask(detect_speech(x, SR), times)
    win = np.zeros(len(times), dtype=bool)
    for s in clip.segments:
        if s.on_screen:
            win |= (times >= s.start - WINDOW_PAD_S) & (times <= s.end + WINDOW_PAD_S)
    out = sync_scores(times, mouth, env, speech, win, fps)
    out["face_found_rate"] = r(float(np.mean(~np.isnan(mouth[win])))) if win.any() else 0.0
    return out


def evaluate(clip: Clip, dub: Dub, ctx: dict) -> MetricResult:
    th = ctx["thresholds"]["lipsync"]
    video = dub.video or clip.video
    if video is None:
        return skipped("lipsync", "No video in the manifest.")
    if not any(s.on_screen for s in clip.segments):
        return skipped("lipsync", "No on-screen lines in this clip.")
    try:
        import cv2  # noqa: F401
        import mediapipe  # noqa: F401
    except Exception as e:  # noqa: BLE001
        return skipped("lipsync", f"MediaPipe/OpenCV not available ({e}). pip install 'revoice-bench[lipsync]'")

    res = MetricResult(name="lipsync", backend="mediapipe-lip-gap x voice-envelope")
    if dub.video is None:
        res.notes.append("No lip-synced video for this dub: scored against the original picture.")
    s = score(clip, video, dub.dialogue or dub.audio, ctx)
    if "corr_at_zero" not in s:
        res.status = "skipped"
        res.notes.append(f"Under a second of on-screen frames with a face (face found in "
                         f"{s.get('face_found_rate', 0):.0%} of them).")
        return res
    res.summary = s
    res.checks = {
        "abs_audio_delay_ms": Check(abs(s["audio_delay_ms"]), th["max_abs_offset_ms"], "<="),
        "corr_at_zero": Check(s["corr_at_zero"], th["min_corr_at_zero"], ">="),
        "mismatch_rate": Check(s["mismatch_rate"], th["max_mismatch_rate"], "<="),
    }
    return res


def reference(clip: Clip, ctx: dict) -> dict | None:
    """The same scores for the original audio on the original picture: the ceiling for this clip."""
    audio = clip.original_dialogue or clip.original_audio
    if clip.video is None or audio is None:
        return None
    try:
        return score(clip, clip.video, audio, ctx)
    except Exception:  # noqa: BLE001
        return None
