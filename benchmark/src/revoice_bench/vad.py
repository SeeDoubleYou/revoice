"""Dependency-free energy VAD.

Good enough on a clean dialogue stem, which is what the pipeline produces anyway. On a full mix with
loud music or effects it will over-detect: give the manifest a dialogue stem for timing and lip-sync.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from .audio import SR, frame_rms_db

Interval = tuple[float, float]


def speech_band(x: np.ndarray, sr: int = SR) -> np.ndarray:
    sos = butter(4, [150, 4000], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, x) if len(x) > 50 else x


def detect_speech(
    x: np.ndarray,
    sr: int = SR,
    rel_db: float = 35.0,
    floor_margin_db: float = 10.0,
    min_speech: float = 0.08,
    merge_gap: float = 0.25,
    pad: float = 0.03,
) -> list[Interval]:
    """Return speech intervals in seconds.

    A frame is speech when it is louder than both (loudest frame - rel_db) and (noise floor + margin).
    Gaps shorter than merge_gap are bridged (word gaps), islands shorter than min_speech dropped.
    """
    if len(x) == 0:
        return []
    t, db = frame_rms_db(speech_band(x, sr), sr)
    peak = np.percentile(db, 99.5)
    floor = np.percentile(db, 10)
    thr = max(peak - rel_db, floor + floor_margin_db)
    active = db > thr
    hop = t[1] - t[0] if len(t) > 1 else 0.01
    intervals: list[Interval] = []
    start = None
    for i, a in enumerate(active):
        if a and start is None:
            start = t[i] - hop / 2
        elif not a and start is not None:
            intervals.append((start, t[i] - hop / 2))
            start = None
    if start is not None:
        intervals.append((start, t[-1] + hop / 2))
    merged: list[list[float]] = []
    for s, e in intervals:
        if merged and s - merged[-1][1] < merge_gap:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    dur = len(x) / sr
    return [(max(0.0, s - pad), min(dur, e + pad)) for s, e in merged if e - s >= min_speech]


def activity_mask(intervals: list[Interval], times: np.ndarray) -> np.ndarray:
    m = np.zeros(len(times), dtype=bool)
    for s, e in intervals:
        m |= (times >= s) & (times <= e)
    return m
