"""Fast tests on synthetic signals. No models needed; ffmpeg is."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from revoice_bench.audio import SR
from revoice_bench.cli import load_thresholds, main
from revoice_bench.manifest import Segment, load_manifest, read_srt
from revoice_bench.metrics.intelligibility import normalize
from revoice_bench.metrics.lipsync import sync_scores
from revoice_bench.metrics.loudness import measure
from revoice_bench.metrics.timing import score_timing
from revoice_bench.vad import detect_speech

SAMPLE = Path(__file__).resolve().parents[1] / "samples" / "synth_nl_en" / "manifest.yaml"
TH = load_thresholds(None)


def voiced(seconds: float, f0: float = 140.0) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    x = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    return (0.2 * x * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))).astype(np.float32)


def track(bursts: list[tuple[float, float]], length: float = 6.0) -> np.ndarray:
    x = np.random.default_rng(0).normal(0, 1e-4, int(length * SR)).astype(np.float32)
    for a, b in bursts:
        x[int(a * SR): int(a * SR) + int((b - a) * SR)] += voiced(b - a)
    return x


def test_vad_finds_bursts():
    found = detect_speech(track([(0.5, 1.5), (3.0, 4.2)]))
    assert len(found) == 2
    assert abs(found[0][0] - 0.5) < 0.06 and abs(found[0][1] - 1.5) < 0.06
    assert abs(found[1][0] - 3.0) < 0.06 and abs(found[1][1] - 4.2) < 0.06


def test_timing_flags_late_and_overrunning_lines():
    segs = [Segment("1", 0.5, 1.5, "A", "Hello there."), Segment("2", 3.0, 4.2, "B", "General Kenobi.")]
    rows, summary = score_timing(segs, [(0.52, 1.48), (3.4, 5.0)], TH["timing"])
    assert rows[0]["fit"] is True
    assert rows[1]["fit"] is False and "start offset" in rows[1]["reason"] and "overrun" in rows[1]["reason"]
    assert summary["fit_rate"] == 0.5
    assert summary["max_overrun_s"] == pytest.approx(0.8)


def test_timing_missing_line():
    segs = [Segment("1", 0.5, 1.5, "A", "Hi."), Segment("2", 3.0, 4.2, "B", "Bye.")]
    rows, summary = score_timing(segs, [(0.5, 1.5)], TH["timing"])
    assert rows[1]["dub_start"] is None and summary["fit_rate"] == 0.5


def test_loudness_of_calibrated_sine(tmp_path):
    # BS.1770: a 997 Hz sine at -20 dBFS peak in one channel reads -23.0 LUFS (mono, K-weighting gain ~0 dB)
    t = np.arange(10 * 48000) / 48000
    x = (10 ** (-20 / 20) * np.sin(2 * np.pi * 997 * t)).astype("<f4")
    p = tmp_path / "sine.f32"
    p.write_bytes(x.tobytes())
    wav = tmp_path / "sine.wav"
    import subprocess

    subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", "48000", "-ac", "1", "-i", str(p), str(wav)],
                   check=True)
    m = measure(wav)
    assert m["integrated_lufs"] == pytest.approx(-23.0, abs=0.2)
    assert m["true_peak_dbtp"] == pytest.approx(-20.0, abs=0.3)


def test_lipsync_recovers_known_delay():
    fps = 25
    rng = np.random.default_rng(1)
    n = 250
    mouth = np.convolve(rng.random(n), np.ones(3) / 3, mode="same")
    env = np.roll(mouth, 3)  # voice 3 frames (120 ms) after the mouth
    t = np.arange(n) / fps
    mask = np.ones(n, dtype=bool)
    s = sync_scores(t, mouth, env, mouth > np.median(mouth), mask, fps)
    assert s["audio_delay_ms"] == 120
    assert s["best_corr"] > 0.95 and s["corr_at_zero"] < s["best_corr"]


def test_normalize_text():
    assert normalize("You could've called me, this MORNING!") == "you couldve called me this morning"


def test_srt_and_manifest_parse():
    clip = load_manifest(SAMPLE)
    assert clip.source_lang == "nl" and len(clip.segments) == 3 and len(clip.dubs) == 3
    cues = read_srt(SAMPLE.parent / "hints.en.srt")
    assert [round(c[0], 2) for c in cues] == [s.start for s in clip.segments]


def test_end_to_end_on_sample(tmp_path):
    """Timing and loudness need nothing but ffmpeg; the fitted dub must beat the naive one."""
    import json

    code = main(["run", str(SAMPLE), "--out", str(tmp_path), "--only", "timing", "loudness"])
    assert code == 0
    res = json.loads((tmp_path / "synth_nl_en.json").read_text())
    good, bad = res["dubs"]["fitted_lipsync"], res["dubs"]["naive"]
    assert good["timing"]["pass"] and good["loudness"]["pass"]
    assert bad["timing"]["pass"] is False and bad["loudness"]["pass"] is False
    assert (tmp_path / "synth_nl_en.md").read_text().startswith("# ReVoice benchmark")
