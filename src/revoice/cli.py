"""Command line: `revoice FILE --to nl` and a few helpers.

    revoice "Home Alone.mkv" --to nl          dub one file (Dutch is the default)
    revoice ~/Movies/Kids --to nl             dub every video in a folder
    revoice ui                                open the app in your browser
    revoice doctor [--to nl]                  which engines can run on this computer
    revoice jobs                              list jobs, finished and paused
    revoice lines JOB                         read a dub's lines
    revoice change JOB FILE.json              correct lines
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
from .lock import Busy, is_busy
from .options import LOUDNESS_PRESETS, Options, format_time, parse_time
from .pipeline import STAGES, Job, default_jobs_root, output_path
from .script import Script

VIDEO_EXT = {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts", ".wmv", ".mpg"}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="revoice",
        description="Dub a video into another language with the original voices.",
        epilog="Other commands: `revoice ui`, `revoice doctor`, `revoice jobs`, `revoice lines`, "
               "`revoice change`, `revoice setup`. "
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
    p.add_argument("--echo", choices=("match", "less", "none"), default="match",
                   help="room echo on the new voices: as much as in the original scene (default), "
                        "less, or none")
    p.add_argument("--songs", choices=["keep"], default="keep",
                   help="keep: songs stay in the original language")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    p.add_argument("--engine", action="append", default=[], metavar="STAGE=NAME",
                   help="force an engine, e.g. --engine voice=elevenlabs "
                        "(stages: " + ", ".join(engines.STAGES) + ")")
    p.add_argument("--audioshake-minutes", type=float, default=20.0, metavar="N",
                   help="with --engine separator=mixed: how much of the film AudioShake may do at "
                        "most (default: 20)")
    p.add_argument("--until", choices=STAGES, default="mix",
                   help="stop after this step, e.g. translate to read the lines before they are "
                        "recorded; the same command without it goes on")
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
    if argv and argv[0] == "lines":
        return cmd_lines(argv[1:])
    if argv and argv[0] == "change":
        return cmd_change(argv[1:])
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
                lipsync=args.lipsync, echo=args.echo, songs=args.songs, device=args.device,
                audioshake_minutes=args.audioshake_minutes,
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
    try:
        with job.lock:
            if args.redo:
                job.reset_from(args.redo)
            result = job.run(args.until)
    except (Exception, KeyboardInterrupt) as e:
        if args.json:           # a script reads this instead of the words below
            print(json.dumps(_ending(e, job)), flush=True)
            return _exit_code(e)
        return _tell(e, job, printer)
    printer.close()
    if result.output is None:
        if args.json:
            print(json.dumps({"kind": "stopped", "after": args.until, "job": job.dir.name}))
        else:
            print(f"\nStopped after {args.until}, as asked. `revoice lines {job.dir.name}` shows the "
                  "lines; the same command without --until goes on.")
        return 0
    if args.json:
        print(json.dumps({"kind": "result", "job": job.dir.name, "output": str(result.output),
                          "lines": result.lines, "dubbed": result.dubbed,
                          "flagged": result.flagged, "speakers": result.speakers,
                          "engines": result.engines}))
        return 0
    mins, secs = divmod(int(result.seconds), 60)
    print(f"\nDone in {mins}m{secs:02d}s: {result.output}")
    print(f"  {result.dubbed} of {result.lines} lines dubbed, {result.speakers} voices; "
          f"engines: " + ", ".join(f"{k} {v}" for k, v in result.engines.items()))
    if result.flagged:
        print(f"  {result.flagged} lines worth a listen (unclear, rushed, overran or not translated): "
              f"revoice lines {job.dir.name} --flagged")
    return 0


# How a dub that did not finish ended, as an exit code and as `kind` in --json.
_ENDINGS = [(KeyboardInterrupt, "paused", 130), (engines.OutOfCredits, "credits", 4),
            (engines.Refused, "refused", 5), (Busy, "busy", 6),
            (engines.EngineUnavailable, "unavailable", 1), (Exception, "failed", 1)]


def _exit_code(e: BaseException) -> int:
    return next(code for cls, _, code in _ENDINGS if isinstance(e, cls))


def _ending(e: BaseException, job: Job) -> dict:
    out = {"kind": next(kind for cls, kind, _ in _ENDINGS if isinstance(e, cls)),
           "job": job.dir.name, "message": str(e)}
    if isinstance(e, engines.OutOfCredits):
        out.update(service=e.service, url=e.url)
    if isinstance(e, engines.Refused):
        out.update(service=e.service, lines=e.lines)
    return out


def _tell(e: BaseException, job: Job, printer) -> int:
    printer.close()
    same = "Run the same command to continue where it stopped."
    if isinstance(e, KeyboardInterrupt):
        print(f"\nPaused. {same}")
    elif isinstance(e, engines.OutOfCredits):
        print(f"\nPaused. {e}\n{e.url}\n{same}")
    elif isinstance(e, engines.Refused):
        print(f"\nStopped. {e}\nSee them with `revoice lines {job.dir.name} --ids "
              f"{','.join(e.lines)}`, change them with `revoice change`. {same}", file=sys.stderr)
    elif isinstance(e, engines.EngineUnavailable):
        print(f"\nrevoice: {e}\nRun `revoice doctor` to see what this computer can use.",
              file=sys.stderr)
    elif isinstance(e, Busy):
        print(f"\nrevoice: {e}", file=sys.stderr)
    else:                       # keep the job folder: the run can be resumed after a fix
        print(f"\nrevoice: {e}\nJob folder: {job.dir} (run the same command to resume)",
              file=sys.stderr)
    return _exit_code(e)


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
    p = argparse.ArgumentParser(prog="revoice jobs", description="List dubs, the newest first.")
    p.add_argument("--json", action="store_true", help="print one JSON line per dub")
    args = p.parse_args(argv)
    root, found = default_jobs_root(), 0
    for d in sorted(root.iterdir() if root.exists() else [], key=lambda d: d.stat().st_mtime,
                    reverse=True):
        s = parts.state_of(d)
        if not s:
            continue
        found += 1
        done = s.get("done", [])
        status = "working" if is_busy(d) else "done" if "mix" in done else \
            f"paused after {done[-1]}" if done else "started"
        if args.json:
            print(json.dumps({"job": d.name, "status": status, "done": done, "folder": str(d),
                              "input": s.get("input"), "output": s.get("output"),
                              "engines": s.get("engines", {}), "options": s.get("options", {})}))
        else:
            print(f"{d.name:32} {status:24} {Path(s.get('input', '?')).name}  ->  "
                  f"{s.get('output') or s.get('options', {}).get('target_lang', '?')}")
    if not found and not args.json:
        print("No jobs yet.")
    return 0


def _job_folder(name: str) -> Path:
    folder = default_jobs_root() / name
    if not name or Path(name).name != name or not (folder / "job.json").exists():
        raise SystemExit(f"revoice: there is no dub {name!r}; `revoice jobs` lists them")
    if not (folder / "script.json").exists():
        raise SystemExit("revoice: this dub has no lines yet; they come with the step transcribe")
    return folder


def cmd_lines(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="revoice lines", description="Read the lines of a dub. Times "
                                                                  "are those of the film.")
    p.add_argument("job", help="the dub, as `revoice jobs` names it")
    p.add_argument("--flagged", action="store_true", help="only lines worth a listen")
    p.add_argument("--start", metavar="TIME", help="from here in the film, e.g. 1:02:30")
    p.add_argument("--end", metavar="TIME", help="up to here")
    p.add_argument("--ids", help="only these lines, e.g. 12,13b")
    p.add_argument("--speakers", action="store_true", help="the speakers instead of the lines")
    p.add_argument("--json", action="store_true", help="one JSON object per line")
    args = p.parse_args(argv)
    folder = _job_folder(args.job)
    script, offset = Script.load(folder / "script.json"), parts.start_of(parts.state_of(folder))
    if args.speakers:
        count: dict[str, int] = {}
        for u in script.speech():
            count[u.speaker] = count.get(u.speaker, 0) + 1
        for s in script.speakers.values():
            row = {"id": s.id, "name": s.name, "kind": s.kind, "lines": count.get(s.id, 0),
                   "sample_seconds": s.voice_ref_seconds}
            print(json.dumps(row, ensure_ascii=False) if args.json else
                  f"{s.id:14} {s.name:26} {s.kind or '?':6} {row['lines']:5} lines")
        return 0
    try:
        first, last = parse_time(args.start) or 0.0, parse_time(args.end)
    except ValueError as e:
        print(f"revoice: {e}", file=sys.stderr)
        return 2
    ids = {x.strip() for x in args.ids.split(",")} if args.ids else None
    for u in script.utterances:
        at = u.start + offset
        if (args.flagged and not u.flags) or at < first or (last is not None and at > last) or \
                (ids is not None and u.id not in ids):
            continue
        name = script.speakers[u.speaker].name if u.speaker in script.speakers else u.speaker
        if args.json:
            print(json.dumps({
                "id": u.id, "start": round(at, 2), "end": round(u.end + offset, 2),
                "speaker": u.speaker, "name": name, "kind": u.kind, "source": u.text,
                "hint": u.hint, "text": u.translation, "candidates": u.candidates,
                "locked": u.locked, "delivery": u.delivery, "emotion": u.emotion, "take": u.take,
                "flags": u.flags, "recorded": str(folder / u.render.path) if u.render else None},
                ensure_ascii=False))
        else:
            print(f"{u.id:>6} {format_time(at):>8}  {name}: {u.text}\n{'':17}"
                  + (u.translation or f"({u.kind}: original voice kept)")
                  + (f"   [{'; '.join(u.flags)}]" if u.flags else ""))
    return 0


def cmd_change(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="revoice change",
        description="Correct lines of a dub. FILE holds a list of changes, e.g. "
                    '[{"id": "12", "text": "Nieuwe woorden."}, {"id": "13", "speaker": "Kevin"}]. '
                    "In a finished dub the changed lines are recorded again (a paid voice costs "
                    "credits for them) and the film is mixed again.")
    p.add_argument("job", help="the dub, as `revoice jobs` names it")
    p.add_argument("file", metavar="FILE", help="JSON file with the changes, or - for stdin")
    p.add_argument("--json", action="store_true", help="print progress as JSON lines")
    args = p.parse_args(argv)
    folder = _job_folder(args.job)
    try:
        text = sys.stdin.read() if args.file == "-" else Path(args.file).read_text(encoding="utf-8")
        data = json.loads(text)
        data = data if isinstance(data, dict) else {"lines": data}
        job = _open(folder, JsonPrinter() if args.json else ProgressPrinter(args.job))
    except (OSError, ValueError) as e:
        print(f"revoice: {e}", file=sys.stderr)
        return 2
    try:
        with job.lock:
            mixed = parts.is_done(job.state)
            done = job.change(data.get("lines", []), data.get("speakers", []))
            mixed = bool(done) and mixed
            if mixed:
                job.run()
                name = job.dir.name         # the later parts are joined to this one
                while (name := parts.next_of(name)) and \
                        parts.is_done(parts.state_of(default_jobs_root() / name)):
                    later = _open(default_jobs_root() / name, *job.progress.listeners)
                    with later.lock:
                        later.reset_from("mix")
                        later.run()
                    job = later
    except ValueError as e:
        print(f"revoice: {e}. Nothing was changed.", file=sys.stderr)
        return 2
    except (Exception, KeyboardInterrupt) as e:
        if args.json:
            print(json.dumps(_ending(e, job)), flush=True)
            return _exit_code(e)
        return _tell(e, job, ProgressPrinter(args.job))
    if args.json:
        print(json.dumps({"kind": "changed", "job": args.job, "lines": done,
                          "output": job.state.get("output") if mixed else None}))
    else:
        print(f"\n{len(done)} lines changed. " + (f"Wrote {job.state['output']}" if mixed else
              "They are recorded when the dub goes on."))
    return 0


def _open(folder: Path, *listeners) -> Job:
    """The dub in `folder`, with the choices it was started with."""
    state, known = parts.state_of(folder), {f.name for f in fields(Options)}
    o = Options(**{k: v for k, v in state["options"].items() if k in known})
    o.work_dir = str(folder)
    return Job(state["input"], o, list(listeners))


if __name__ == "__main__":
    raise SystemExit(main())
