#!/usr/bin/env python3
"""Download the reference films once, cut the reference clips and write a manifest for each.

    python reference/fetch_reference.py --out clips/            # all clips
    python reference/fetch_reference.py --only tos_breakup      # one clip
    python reference/fetch_reference.py --source tears_of_steel=/path/to/tos.mov   # use a local copy

Each clip folder gets original.mp4, original_mix.flac and manifest.yaml with an empty `dubs:` list.
Dubbing systems write their outputs next to it and add them to `dubs:` (see benchmark/README.md).
The source-language subtitle line goes in `source_text`; fill `target_text` with the dub script.

With --separate, Demucs (pip install demucs; downloads its model on first use) splits the original into
original_dialogue.flac, which makes timing, speaker and lip-sync scores much more reliable.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}", file=sys.stderr)
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    print(f"  sha256 {sha256(dest)}", file=sys.stderr)
    return dest


def ff(*args: str):
    subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)


def separate(mix: Path, out: Path):
    """Vocals stem with Demucs, written as original_dialogue.flac."""
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([sys.executable, "-m", "demucs", "--two-stems", "vocals", "-o", td, str(mix)], check=True)
        vocals = next(Path(td).rglob("vocals.wav"))
        ff("-i", str(vocals), "-ac", "1", str(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", type=Path, default=HERE / "reference_set.yaml")
    ap.add_argument("--out", type=Path, default=Path("clips"))
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "revoice_bench" / "sources")
    ap.add_argument("--only", nargs="+", help="clip ids to fetch")
    ap.add_argument("--source", action="append", default=[], metavar="NAME=PATH",
                    help="use a local file for a source instead of downloading it")
    ap.add_argument("--separate", action="store_true", help="make a dialogue stem with Demucs")
    args = ap.parse_args()
    if not shutil.which("ffmpeg"):
        sys.exit("ffmpeg not found")

    ref = yaml.safe_load(args.set.read_text())
    local = dict(s.split("=", 1) for s in args.source)
    for clip in ref["clips"]:
        if args.only and clip["id"] not in args.only:
            continue
        src_info = ref["sources"][clip["source"]]
        if clip["source"] in local:
            src = Path(local[clip["source"]])
        else:
            src = download(src_info["url"], args.cache / Path(src_info["url"]).name)
        d = args.out / clip["id"]
        d.mkdir(parents=True, exist_ok=True)
        t0, t1 = float(clip["start"]), float(clip["end"])
        # accurate seek (re-encode), so clip time 0 is exactly t0
        ff("-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{t1 - t0:.3f}", "-map", "0:v:0", "-map", "0:a:0",
           "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", str(d / "original.mp4"))
        ff("-ss", f"{t0:.3f}", "-i", str(src), "-t", f"{t1 - t0:.3f}", "-map", "0:a:0", "-ar", "48000",
           str(d / "original_mix.flac"))
        manifest = {
            "id": clip["id"],
            "source_lang": src_info["language"],
            "target_lang": "nl",
            "license": src_info["license"],
            "notes": clip.get("why", "").strip(),
            "video": "original.mp4",
            "original_audio": "original_mix.flac",
            "segments": [
                {
                    "id": str(i),
                    "speaker": s["speaker"],
                    "start": round(s["start"] - t0, 3),
                    "end": round(s["end"] - t0, 3),
                    "source_text": s["text"],
                    "target_text": "",
                }
                for i, s in enumerate(clip["segments"], 1)
            ],
            "dubs": [],
        }
        if args.separate:
            separate(d / "original_mix.flac", d / "original_dialogue.flac")
            manifest["original_dialogue"] = "original_dialogue.flac"
        (d / "manifest.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True))
        print(f"wrote {d}", file=sys.stderr)


if __name__ == "__main__":
    main()
