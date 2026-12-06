"""revoice-bench command line."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

import yaml

from .manifest import load_manifest
from .report import render
from .runner import METRICS, run_clip


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_thresholds(path: str | None) -> dict:
    base = yaml.safe_load(resources.files("revoice_bench").joinpath("thresholds.yaml").read_text())
    if path:
        base = _deep_merge(base, yaml.safe_load(Path(path).read_text()))
    return base


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="revoice-bench", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="score the dubs listed in one or more clip manifests")
    run.add_argument("manifests", nargs="+", type=Path)
    run.add_argument("--out", type=Path, default=Path("bench-results"), help="output folder")
    run.add_argument("--only", nargs="+", choices=list(METRICS), help="run only these metrics")
    run.add_argument("--asr", default="auto", choices=["auto", "faster-whisper", "pocketsphinx", "none"])
    run.add_argument("--whisper-model", default="small", help="faster-whisper model name or path")
    run.add_argument("--profile", help="loudness profile from thresholds.yaml (default: ebu_r128)")
    run.add_argument("--thresholds", help="YAML that overrides the default thresholds")
    run.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)

    opts = {
        "only": args.only,
        "asr": args.asr,
        "whisper_model": args.whisper_model,
        "profile": args.profile,
        "thresholds": load_thresholds(args.thresholds),
        "verbose": args.verbose,
    }
    if args.profile and args.profile not in opts["thresholds"]["loudness_profiles"]:
        p.error(f"unknown loudness profile {args.profile}")

    args.out.mkdir(parents=True, exist_ok=True)
    any_fail = False
    for mpath in args.manifests:
        clip = load_manifest(mpath)
        print(f"[revoice-bench] {clip.id}: {len(clip.dubs)} dub(s), {len(clip.segments)} lines", file=sys.stderr)
        result = run_clip(clip, opts)
        (args.out / f"{clip.id}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        md = render(result)
        (args.out / f"{clip.id}.md").write_text(md)
        print(md)
        for d in result["dubs"].values():
            if "error" in d or any(m.get("status") == "error" for m in d.values()):
                any_fail = True
    print(f"[revoice-bench] results in {args.out}/", file=sys.stderr)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
