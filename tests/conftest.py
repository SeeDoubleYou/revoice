import subprocess
from pathlib import Path

import pytest

SRC_NL = """1
00:00:00,500 --> 00:00:02,500
Waar is iedereen gebleven?

2
00:00:03,000 --> 00:00:05,500
Ik denk dat ze naar Parijs zijn.

3
00:00:06,000 --> 00:00:08,000
Hahaha!
"""

HINT_EN = """1
00:00:00,500 --> 00:00:02,500
Where did everyone go?

2
00:00:03,000 --> 00:00:05,500
I think they went to Paris.
"""


def make_clip(folder: Path, ext: str = ".mp4", seconds: int = 9) -> Path:
    """A tiny video: test picture, a music-like tone bed, and bursts of 'speech' where the
    subtitles say someone talks."""
    clip = folder / f"clip{ext}"
    speech = "+".join(
        f"between(t,{a},{b})*0.3*sin(2*PI*180*t)*(0.5+0.5*sin(2*PI*4*t))"
        for a, b in [(0.5, 2.5), (3.0, 5.5), (6.0, 8.0)])
    audio = f"aevalsrc='0.05*sin(2*PI*440*t)+{speech}|0.05*sin(2*PI*440*t)+{speech}':s=48000:d={seconds}"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc=size=160x120:rate=10:d={seconds}",
         "-f", "lavfi", "-i", audio, "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-metadata:s:a:0", "language=dut", str(clip)], check=True)
    (folder / "clip.nl.srt").write_text(SRC_NL, encoding="utf-8")
    (folder / "clip.en.srt").write_text(HINT_EN, encoding="utf-8")
    return clip


@pytest.fixture
def clip(tmp_path):
    return make_clip(tmp_path)


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("REVOICE_HOME", str(tmp_path / "home"))
