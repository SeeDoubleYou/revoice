"""Command line: `revoice FILE --to nl` and a few helpers.

    revoice "Home Alone.mkv" --to nl          dub one file (Dutch is the default)
    revoice ~/Movies/Kids --to nl             dub every video in a folder
    revoice ui                                open the app in your browser
    revoice doctor [--to nl]                  which engines can run on this computer
    revoice jobs                              list jobs, finished and paused
    revoice setup voxcpm                      install the local voice engine

Ctrl+C pauses a run; the same command resumes it.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import fields
from pathlib import Path

from . import __version__, engines, keys, parts
from .events import STEPS, Event
from .languages import LANGUAGES, resolve
from .options import LOUDNESS_PRESETS, Options, format_time, parse_time
from .pipeline import STAGES, Job, default_jobs_root, output_path

VIDEO_EXT = {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".wmv", ".mpg"}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="revoice",
        description="Dub a video into another language with the original voices.",
        epilog="Other commands: `revoice ui`, `revoice doctor`, `revoice jobs`, `revoice setup voxcpm`. "
               "Ctrl+C pauses; the same command resumes.")
    p.add_argument("inputs", nargs="+", metavar="FILE", help="video file(s) or folder(s)")
    p.add_argument("--to", dest="to", default="nl", help="language to dub into (default: nl)")
    p.add_argument("--from", dest="source", help="spoken language of the original "
                                                  "(default: detect)")
    p.add_argument("--subs", action="append", default=[], metavar="SRT",
                   help="subtitle file to use as a translation hint")
    p.add_argument("--start", metavar="TIME", help="dub only a part: where it starts, "
                                                   "e.g. 1:02:30 or 90 (seconds)")
    p.add_argument("--length", metavar="TIME", help="how long that part is, e.g. 2:00 "
                                                    "(default: to the end)")
    p.add_argument("--continue", dest="carry_on", action="store_true",
                   help="dub the next part, from where the last one stopped (--length: how much), "
                        "and join them into one film")
    p.add_argument("--quality", choices=["standard", "premium"], default="standard",
                   help="premium uses paid APIs (ElevenLabs, AudioShake) where keys are set")
    p.add_argument("-o", "--output", help="output file (default: next to the input, "
                                          "Movie.nl.mkv)")
    p.add_argument("--loudness", choices=list(LOUDNESS_PRESETS), default="match",
                   help="match = same loudness as the original track (default)")
    p.add_argument("--lipsync", choices=["off", "closeups"], default="off",
                   help=argparse.SUPPRESS)
    p.add_argument("--songs", choices=["keep"], default="keep",
                   help="keep: songs stay in the original language")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    p.add_argument("--engine", action="append", default=[], metavar="STAGE=NAME",
                   help="force an engine, e.g. --engine voice=elevenlabs "
                        "(stages: " + ", ".join(engines.STAGES) + ")")
    p.add_argument("--redo", choices=STAGES, help="redo this step and everything after it")
    p.add_argument("--work-dir", help="job folder (default: ~/.revoice/jobs/...)")
    p.add_argument("--estimate", action="store_true",
                   help="show the plan (engines, length) without dubbing")
    p.add_argument("--json", action="store_true", help="print progress as JSON lines")
    p.add_argument("--version", action="version", version=f"revoice {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    keys.load_into_env()        # service keys saved in the app's Settings
    if argv and argv[0] == "doctor":
        return cmd_doctor(argv[1:])
    if argv and argv[0] == "jobs":
        return cmd_jobs(argv[1:])
    if argv and argv[0] == "setup":
        from .setup import main as setup_main
        return setup_main(argv[1:])
    if argv and argv[0] == "ui":
        from .ui import main as ui_main
        return ui_main(argv[1:])
    args = _parser().parse_args(argv)
    try:
        target = resolve(args.to)
        if args.source:
            resolve(args.source)
    except ValueError as e:
        print(f"revoice: {e}", file=sys.stderr)
        return 2
    if not target.ready:
        print(f"Note: {target.name} is not tuned yet (ready: Dutch, English). Continuing.",
              file=sys.stderr)
    files = _expand(args.inputs)
    if not files:
        print("revoice: no video files found", file=sys.stderr)
        return 2
    if args.output and len(files) > 1:
        print("revoice: -o works with one input file only", file=sys.stderr)
        return 2
    code = 0
    for f in files:
        code = max(code, _dub_one(f, args, target.code))
    return code


def _expand(inputs: list[str]) -> list[Path]:
    out = []
    for i in inputs:
        p = Path(i).expanduser()
        if p.is_dir():
            out += sorted(x for x in p.iterdir()
                          if x.suffix.lower() in VIDEO_EXT and not _is_our_output(x))
        else:
            out.append(p)
    return out


def _is_our_output(p: Path) -> bool:
    parts = p.stem.rsplit(".", 1)
    return len(parts) == 2 and parts[1] in LANGUAGES


def _options(args, target: str) -> Options:
    o = Options(target_lang=target, source_lang=args.source, subs=args.subs,
                start=parse_time(args.start), length=parse_time(args.length),
                quality=args.quality, output=args.output, loudness=args.loudness,
                lipsync=args.lipsync, songs=args.songs, device=args.device,
                work_dir=args.work_dir)
    for spec in args.engine:
        stage, _, name = spec.partition("=")
        if stage not in engines.STAGES or not name:
            raise SystemExit(f"revoice: bad --engine {spec!r}; use STAGE=NAME, stages: "
                             + ", ".join(engines.STAGES))
        setattr(o, stage, name)
    return o


def _next_part(path: Path, args, target: str) -> Options:
    last = parts.latest(path.resolve(), target)
    if last is None:
        raise ValueError("no part of this film was dubbed yet; start with --start and --length")
    state = parts.state_of(last)
    if not parts.is_done(state):            # it was paused: finish it
        known = {f.name for f in fields(Options)}
        o = Options(**{k: v for k, v in state["options"].items() if k in known})
        o.work_dir = str(last)
    else:
        o = parts.carry_on(last, parse_time(args.length))
    print(f"Carrying on from {format_time(o.start or 0)}.", file=sys.stderr)
    return o


def _dub_one(path: Path, args, target: str) -> int:
    if not path.is_file():
        print(f"revoice: {path}: not found", file=sys.stderr)
        return 1
    try:
        opts = _next_part(path, args, target) if args.carry_on else _options(args, target)
        if opts.lipsync != "off":
            print("Lip-sync is not in this version yet; dubbing without it.", file=sys.stderr)
            opts.lipsync = "off"
        printer = JsonPrinter() if args.json else ProgressPrinter(path.name)
        job = Job(path, opts, [printer])
    except (ValueError, FileNotFoundError) as e:
        print(f"revoice: {e}", file=sys.stderr)
        return 2
    if args.estimate:
        return _estimate(job)
    if args.redo:
        job.reset_from(args.redo)
    try:
        result = job.run()
    except KeyboardInterrupt:
        printer.close()
        print("\nPaused. Run the same command to continue where it stopped.")
        return 130
    except engines.OutOfCredits as e:
        printer.close()
        print(f"\nPaused. {e}\n{e.url}\nRun the same command to continue where it stopped.")
        return 130
    except engines.EngineUnavailable as e:
        printer.close()
        print(f"\nrevoice: {e}\nRun `revoice doctor` to see what this computer can use.",
              file=sys.stderr)
        return 1
    except Exception as e:  # keep the job folder: the run can be resumed after a fix
        printer.close()
        print(f"\nrevoice: {e}\nJob folder: {job.dir} (run the same command to resume)",
              file=sys.stderr)
        return 1
    printer.close()
    if args.json:
        print(json.dumps({"kind": "result", "output": str(result.output),
                          "lines": result.lines, "dubbed": result.dubbed,
                          "flagged": result.flagged, "speakers": result.speakers,
                          "engines": result.engines}))
        return 0
    mins, secs = divmod(int(result.seconds), 60)
    print(f"\nDone in {mins}m{secs:02d}s: {result.output}")
    print(f"  {result.dubbed} of {result.lines} lines dubbed, {result.speakers} voices; "
          f"engines: " + ", ".join(f"{k} {v}" for k, v in result.engines.items()))
    if result.flagged:
        print(f"  {result.flagged} lines worth a listen (rushed, overran or not translated); "
              f"see {job.dir / 'script.json'}")
    return 0


def _estimate(job: Job) -> int:
    from . import media
    info = media.probe(job.input)
    o = job.options
    print(f"{job.input.name}: {info.duration / 60:.1f} min, dub into "
          f"{LANGUAGES[o.target_lang].name}, quality {o.quality}, device {job.device}")
    for stage in engines.STAGES:
        lang = o.target_lang if stage == "voice" else None
        try:
            cls, _ = engines.choose(stage, getattr(o, stage), o.quality, lang)
            print(f"  {stage:12} {cls.name:15} {cls.description}")
        except engines.EngineUnavailable as e:
            print(f"  {stage:12} {'(none)':15} {str(e).splitlines()[0]}")
    if o.is_part:
        print(f"Part: from {format_time(o.start or 0)}, "
              + (f"{format_time(o.length)} long" if o.length is not None else "to the end"))
    print(f"Output: {o.output or output_path(job.input, o, info.duration)}")
    return 0


class ProgressPrinter:
    """One updating line per step on a terminal; plain lines when piped to a log."""

    def __init__(self, name: str):
        self.name = name
        self.step: str | None = None
        self.in_line = False
        self.tty = sys.stdout.isatty()
        self.width = shutil.get_terminal_size((100, 20)).columns

    def _break(self) -> None:
        if self.in_line:
            print()
            self.in_line = False

    def __call__(self, ev: Event) -> None:
        if ev.kind == "warning":
            self._break()
            print(f"  ! {ev.message}", flush=True)
            return
        n = [k for k, _ in STEPS].index(ev.step) + 1
        if ev.step != self.step:
            self._break()
            self.step = ev.step
            if not self.tty:
                print(f"[{n}/{len(STEPS)}] {ev.label}", flush=True)
        if ev.kind == "done":
            self._break()
            return
        if not self.tty:
            if ev.kind == "info":
                print(f"      {ev.message}", flush=True)
            return
        bar = "#" * int(ev.fraction * 20)
        eta = ""
        if ev.eta_seconds and ev.overall < 1:
            m, s = divmod(int(ev.eta_seconds), 60)
            eta = f"  ~{m}m{s:02d}s left"
        line = f"[{n}/{len(STEPS)}] {ev.label} [{bar:<20}] {ev.message}{eta}"
        print("\r" + line[: self.width - 1].ljust(self.width - 1), end="", flush=True)
        self.in_line = True

    def close(self) -> None:
        self._break()


class JsonPrinter:
    def __call__(self, ev: Event) -> None:
        print(json.dumps({"kind": ev.kind, "step": ev.step, "label": ev.label,
                          "fraction": round(ev.fraction, 3), "overall": round(ev.overall, 3),
                          "message": ev.message, "eta_seconds": ev.eta_seconds}), flush=True)

    def close(self):
        pass


def cmd_doctor(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="revoice doctor")
    p.add_argument("--to", default="nl")
    args = p.parse_args(argv)
    lang = resolve(args.to).code
    from . import media
    from .pipeline import detect_device
    try:
        media.require_ffmpeg()
        ff = "ok" + ("" if media.has_rubberband() else
                     " (no Rubber Band filter: time stretch uses atempo, slightly lower quality)")
    except media.MediaError as e:
        ff = str(e)
    print(f"revoice {__version__}   ffmpeg: {ff}   device: {detect_device()}")
    for quality in ("standard", "premium"):
        print(f"\n{quality.capitalize()} quality would use:")
        for stage in engines.STAGES:
            try:
                cls, _ = engines.choose(stage, "auto", quality, lang if stage == "voice" else None)
                mark = "  (fallback: lower quality)" if cls.tier == "fallback" else ""
                print(f"  {stage:12} {cls.name}{mark}")
            except engines.EngineUnavailable:
                print(f"  {stage:12} none available")
    print("\nAll engines:")
    for stage, name, desc, problem in engines.status(lang):
        state = "ready" if problem is None else f"not ready: {problem}"
        print(f"  {stage:12} {name:15} {state}")
    return 0


def cmd_jobs(argv: list[str]) -> int:
    root = default_jobs_root()
    if not root.exists():
        print("No jobs yet.")
        return 0
    for d in sorted(root.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        st = d / "job.json"
        if not st.exists():
            continue
        s = json.loads(st.read_text())
        done = s.get("done", [])
        status = "done" if "mix" in done else f"paused after {done[-1]}" if done else "started"
        print(f"{status:24} {Path(s.get('input', '?')).name}  ->  "
              f"{s.get('output') or s.get('options', {}).get('target_lang', '?')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
