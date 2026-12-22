#!/usr/bin/env python3
"""Build a blinded MOS listening-test package (see PROTOCOL.md) from clip manifests.

Output folder:
  test.html            the page raters open; works offline, no server needed
  media/Sxxx.mp4       stimuli with random names; media/R_<clip>.mp4 is the reference per clip
  key.csv              stimulus -> clip, system. Keep this away from raters.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from revoice_bench.manifest import load_manifest  # noqa: E402

QUESTIONS = [
    {"id": "naturalness", "text": "How natural does the voice sound?",
     "labels": ["bad", "poor", "fair", "good", "excellent"]},
    {"id": "similarity", "text": "Does this sound like the same actor as in the reference? Ignore the language.",
     "labels": ["definitely different", "probably different", "not sure", "probably the same", "definitely the same"]},
    {"id": "sync", "text": "How well do the voice and the lips and timing on screen go together?",
     "labels": ["very distracting", "distracting", "noticeable", "barely noticeable", "not noticeable"]},
    {"id": "overall", "text": "How acceptable is this as a professional dub?",
     "labels": ["bad", "poor", "fair", "good", "excellent"]},
]


def mux(video: Path, audio: Path, out: Path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
                    "-shortest", str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("manifests", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("mos-test"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-reference", action="store_true", help="leave out the hidden reference stimulus")
    ap.add_argument("--no-repeats", action="store_true", help="leave out the repeated stimulus per clip")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    media = args.out / "media"
    media.mkdir(parents=True, exist_ok=True)
    items, refs, key = [], {}, []
    for mpath in args.manifests:
        clip = load_manifest(mpath)
        if clip.video is None:
            print(f"skip {clip.id}: the MOS test needs a video", file=sys.stderr)
            continue
        ref = media / f"R_{clip.id}.mp4"
        mux(clip.video, clip.original_audio, ref)
        refs[clip.id] = ref.relative_to(args.out).as_posix()
        systems = [(d.name, d.video or clip.video, d.audio) for d in clip.dubs]
        if not args.no_reference:
            systems.append(("__hidden_reference__", clip.video, clip.original_audio))
        clip_items = []
        for name, video, audio in systems:
            sid = f"S{rng.randrange(10**5):05d}"
            while any(k["stimulus"] == sid for k in key):
                sid = f"S{rng.randrange(10**5):05d}"
            out = media / f"{sid}.mp4"
            mux(video, audio, out)
            key.append({"stimulus": sid, "clip": clip.id, "system": name})
            clip_items.append({"stimulus": sid, "clip": clip.id, "src": out.relative_to(args.out).as_posix()})
        if not args.no_repeats and clip_items:
            rep = dict(rng.choice(clip_items))
            rep["repeat"] = True
            clip_items.append(rep)
        items += clip_items

    with open(args.out / "key.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stimulus", "clip", "system"])
        w.writeheader()
        w.writerows(key)
    config = {"items": items, "references": refs, "questions": QUESTIONS}
    page = (HERE / "template.html").read_text().replace("/*CONFIG*/null", json.dumps(config))
    (args.out / "test.html").write_text(page)
    print(f"wrote {args.out}/test.html with {len(items)} stimuli; key in {args.out}/key.csv", file=sys.stderr)


if __name__ == "__main__":
    main()
