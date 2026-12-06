"""Timing fit: does each dubbed line start and end where the original line does on screen?

The reference is the original segment timing from the manifest (which is where the actor's mouth moves).
Dub speech is found with the energy VAD on the dub dialogue stem (or the mix if no stem is given).
"""

from __future__ import annotations

import re

import numpy as np

from ..audio import SR
from ..manifest import Clip, Dub, Segment
from ..vad import Interval, detect_speech
from . import Check, MetricResult, r

SEARCH_BEFORE = 1.0
SEARCH_AFTER = 1.5


def assign_intervals(segments: list[Segment], speech: list[Interval]) -> dict[str, list[Interval]]:
    """Give every detected speech interval to the line it overlaps most, else the nearest line in reach."""
    out: dict[str, list[Interval]] = {s.id: [] for s in segments}
    for a, b in speech:
        best, best_score = None, 0.0
        for s in segments:
            ov = min(b, s.end) - max(a, s.start)
            if ov > best_score:
                best, best_score = s, ov
        if best is None:
            cands = [
                (min(abs(a - s.end), abs(b - s.start)), s)
                for s in segments
                if s.start - SEARCH_BEFORE <= b and a <= s.end + SEARCH_AFTER
            ]
            if cands:
                best = min(cands, key=lambda c: c[0])[1]
        if best is not None:
            out[best.id].append((a, b))
    return out


def chars(text: str) -> int:
    return len(re.sub(r"[\W_]+", "", text, flags=re.UNICODE))


def score_timing(segments: list[Segment], speech: list[Interval], th: dict) -> tuple[list[dict], dict]:
    assigned = assign_intervals(segments, speech)
    rows = []
    for i, s in enumerate(segments):
        nxt = segments[i + 1].start if i + 1 < len(segments) else None
        iv = assigned[s.id]
        if not iv:
            rows.append({"id": s.id, "speaker": s.speaker, "orig_start": s.start, "orig_end": s.end,
                         "dub_start": None, "dub_end": None, "fit": False, "reason": "no dub speech found"})
            continue
        ds, de = min(a for a, _ in iv), max(b for _, b in iv)
        start_off = ds - s.start
        end_off = de - s.end
        inter = max(0.0, min(de, s.end) - max(ds, s.start))
        union = max(de, s.end) - min(ds, s.start)
        collides = nxt is not None and de > nxt + 0.05
        cps = chars(s.target_text) / max(de - ds, 1e-3) if s.target_text else None
        reasons = []
        if abs(start_off) > th["start_tolerance_s"]:
            reasons.append("start offset")
        if end_off > th["max_overrun_s"]:
            reasons.append("overrun")
        if -end_off > th["max_underrun_s"]:
            reasons.append("ends early")
        if collides:
            reasons.append("runs into next line")
        rows.append({
            "id": s.id, "speaker": s.speaker,
            "orig_start": r(s.start), "orig_end": r(s.end), "dub_start": r(ds), "dub_end": r(de),
            "start_offset_s": r(start_off), "end_offset_s": r(end_off),
            "duration_ratio": r((de - ds) / max(s.duration, 1e-3)),
            "iou": r(inter / union if union > 0 else 0.0),
            "chars_per_s": r(cps, 1),
            "fit": not reasons, "reason": ", ".join(reasons),
        })
    found = [x for x in rows if x["dub_start"] is not None]
    summary = {
        "lines": len(rows),
        "lines_with_dub_speech": len(found),
        "fit_rate": r(np.mean([x["fit"] for x in rows])) if rows else None,
        "mean_abs_start_offset_s": r(np.mean([abs(x["start_offset_s"]) for x in found])) if found else None,
        "mean_overrun_s": r(np.mean([max(0.0, x["end_offset_s"]) for x in found])) if found else None,
        "max_overrun_s": r(max(max(0.0, x["end_offset_s"]) for x in found)) if found else None,
        "mean_iou": r(np.mean([x["iou"] for x in found])) if found else None,
        "max_chars_per_s": r(max((x["chars_per_s"] or 0) for x in found), 1) if found else None,
    }
    return rows, summary


def evaluate(clip: Clip, dub: Dub, ctx: dict) -> MetricResult:
    th = ctx["thresholds"]["timing"]
    res = MetricResult(name="timing", backend="energy-vad")
    src = dub.dialogue or dub.audio
    if dub.dialogue is None:
        res.notes.append("No dub dialogue stem: VAD runs on the full mix, so music and effects can count as speech.")
    x = ctx["load"](src)
    speech = detect_speech(x, SR)
    rows, summary = score_timing(clip.segments, speech, th)
    res.per_segment = rows
    res.summary = summary
    res.checks = {
        "fit_rate": Check(summary["fit_rate"], th["min_fit_rate"], ">="),
        "max_overrun_s": Check(summary["max_overrun_s"], th["max_overrun_s"], "<="),
        "max_chars_per_s": Check(summary["max_chars_per_s"], th["max_chars_per_s"], "<="),
    }
    return res
