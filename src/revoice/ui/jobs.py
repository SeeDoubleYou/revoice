"""Dub jobs for the browser app: a queue that runs one dub at a time, and editing of finished ones.

Everything is stored in the job folders the command line uses too, so a dub started in the terminal
shows up in the app and the other way round. `job.json` belongs to the pipeline; the app keeps its own
notes (status, error, the request itself) next to it in `ui.json`.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
from bisect import bisect_left
from dataclasses import fields
from pathlib import Path

from ..atomic import read_text, replace
from ..events import STEPS
from ..keys import home
from ..languages import LANGUAGES, resolve
from ..lock import Busy, is_busy
from ..options import Options, format_time, parse_time
from .. import parts
from ..pipeline import STAGES, apply_changes, default_jobs_root, job_id
from ..script import Render, Script, Speaker, Utterance

PAUSE_GRACE = 60            # seconds a worker gets to stop by itself after Pause
REVIEW_IDLE = 300           # seconds a loaded voice model stays in memory between re-records
OPTION_NAMES = {f.name for f in fields(Options)} - {"work_dir", "target_lang", "after"}


class UserError(Exception):
    """A problem to show to the person as is."""

    def __init__(self, message: str, code: int = 400, **extra):
        super().__init__(message)
        self.code = code
        self.extra = extra


def uploads_root() -> Path:
    return home() / "uploads"


def _read_json(path: Path) -> dict:
    try:
        return json.loads(read_text(path))
    except (OSError, ValueError):
        return {}


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    replace(tmp, path)


class Worker:
    """A `revoice.ui.worker` process and its JSON-lines channel."""

    def __init__(self, folder: Path, spec: dict):
        self.log = folder / "app.log"
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "revoice.ui.worker"], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf-8", bufsize=1)
        self.send(spec)

    def send(self, msg: dict) -> None:
        try:
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
        except OSError:
            pass                    # it already ended; the reader sees that

    def read(self) -> dict | None:
        line = self.proc.stdout.readline()
        return json.loads(line) if line else None

    def stop(self, grace: float = 10) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def log_tail(self) -> str:
        try:
            lines = self.log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        except OSError:
            return ""
        return lines[-1] if lines else ""


class Live:
    """What the app knows about a queued or running dub, from the worker's events."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.status = "queued"          # queued | running | pausing
        self.discard = False            # Cancel: throw the job away once it has stopped
        self.worker: Worker | None = None
        self.started = time.time()
        self.step: str | None = None
        self.overall = 0.0
        self.eta: float | None = None
        self.eta_at = 0.0
        self.notes: dict[str, str] = {}
        self.fractions: dict[str, float] = {}
        self.times: dict[str, list[float]] = {}
        self.warnings: list[str] = []
        self.warned_in: dict[str, str] = {}     # warning -> the step it came from
        self.lines: list[dict] = []     # newest finished lines, to listen to while it works

    def on_event(self, ev: dict) -> None:
        step = ev["step"]
        self.step = step
        if step not in self.fractions and not ev["message"].startswith("already done"):
            # The step runs again: what went wrong in it last time no longer holds.
            self.warnings = [w for w in self.warnings if self.warned_in.get(w) != step]
        self.overall = ev["overall"]
        self.eta, self.eta_at = ev["eta"], time.time()
        self.fractions[step] = ev["fraction"]
        self.times.setdefault(step, [time.time(), 0.0])[1] = time.time()
        if ev["kind"] == "warning":
            self.warned_in[ev["message"]] = step
            if ev["message"] not in self.warnings:
                self.warnings.append(ev["message"])
        elif ev["message"] and ev["kind"] != "done":
            self.notes[step] = ev["message"]
        line = ev["data"].get("line")
        if line and line.get("path"):
            self.lines = [line, *(x for x in self.lines if x["id"] != line["id"])][:4]

    def progress(self) -> dict:
        eta = None if self.eta is None else max(0, self.eta - (time.time() - self.eta_at))
        steps = []
        for key, label in STEPS:
            f = self.fractions.get(key)
            state = "pending" if f is None else "active" if key == self.step and f < 1 else "done"
            t = self.times.get(key)
            end = time.time() if t and state == "active" else t[1] if t else 0
            steps.append({"key": key, "label": label, "state": state, "fraction": f or 0,
                          "note": self.notes.get(key, ""), "seconds": end - t[0] if t else None})
        return {"overall": self.overall, "eta": eta, "steps": steps, "started": self.started,
                "lines": self.lines}


class JobManager:
    def __init__(self, defaults: dict | None = None):
        self.defaults = defaults or {}      # Options every dub starts from (`revoice ui --engine`)
        self.lock = threading.RLock()
        self.queue: list[Live] = []
        self.current: Live | None = None
        self.closing = False
        self._review: tuple[str, Worker] | None = None
        self._review_lock = threading.Lock()        # one re-record at a time
        self._review_timer: threading.Timer | None = None
        self._recording: dict[tuple[str, str], float] = {}      # (job, line) -> since when
        self._scripts: dict[Path, tuple[int, Script]] = {}

    # ---- lookup --------------------------------------------------------------------------------

    def folder(self, job: str) -> Path:
        d = default_jobs_root() / job
        if not re.fullmatch(r"[A-Za-z0-9-]+", job) or not d.is_dir():
            raise UserError("This dub no longer exists.", 404)
        return d

    def _live(self, job: str) -> Live | None:
        if self.current and self.current.spec["id"] == job:
            return self.current
        return next((x for x in self.queue if x.spec["id"] == job), None)

    def script(self, job: str) -> Script | None:
        path = self.folder(job) / "script.json"
        try:
            stamp = path.stat().st_mtime_ns
        except FileNotFoundError:
            return None
        cached = self._scripts.get(path)
        if cached is None or cached[0] != stamp:
            cached = (stamp, Script.load(path))
            self._scripts[path] = cached
        return cached[1]

    def state(self, job: str) -> dict:
        return _read_json(self.folder(job) / "job.json")

    def _request(self, folder: Path) -> dict | None:
        """The input and options of a job, also when it was started on the command line."""
        ui, st = _read_json(folder / "ui.json"), _read_json(folder / "job.json")
        source = ui.get("input") or st.get("input")
        options = ui.get("options") or st.get("options")
        if not source or not options:
            return None
        known = {f.name for f in fields(Options)}
        return {"id": folder.name, "input": source,
                "options": {k: v for k, v in options.items() if k in known}}

    def summary(self, job: str) -> dict | None:
        folder = self.folder(job)
        req = self._request(folder)
        if req is None:
            return None
        with self.lock:         # together, or a dub that ends in between looks paused
            ui, st = _read_json(folder / "ui.json"), _read_json(folder / "job.json")
            live = self._live(job)
            status = live.status if live else None
            overall = live.overall if live else None
            ahead = self.queue.index(live) + 1 if live in self.queue else 0
        if status is None:
            status = "done" if "mix" in st.get("done", []) else \
                "failed" if ui.get("status") == "failed" else "paused"
        name, opts = Path(req["input"]).name, req["options"]
        if opts.get("start") is not None or opts.get("length") is not None:
            start, length = opts.get("start") or 0, opts.get("length")
            name += f" ({format_time(start)}\N{EN DASH}" + \
                (format_time(start + length) if length is not None else "end") + ")"
        source, target = st.get("media", {}).get("audio_lang"), req["options"]["target_lang"]
        return {"id": job, "name": name, "input": req["input"],
                "status": status, "overall": overall, "ahead": ahead,
                "target": target, "target_name": LANGUAGES[target].name,
                "source_name": LANGUAGES[source].name if source in LANGUAGES else None,
                "engines": st.get("engines", {}), "echo": opts.get("echo", "match"),
                "error": ui.get("error") if status in ("failed", "paused") else None,
                "credits": ui.get("credits") if status == "paused" else None,
                # The lines can be read and corrected before (or while) they are recorded.
                "lines_ready": status in ("paused", "failed") and "translate" in st.get("done", []),
                "check": status == "paused" and ui.get("status") == "check",
                "refused": ui.get("refused") or [] if status == "failed" else [],
                # Run outside the app since: whoever did that may not be finished with it.
                "outside": live is None and self._newer(folder / "job.json", folder / "ui.json"),
                "needs_setup": bool(ui.get("needs_setup")) and status == "failed",
                # A command or an agent works on it, outside the app.
                "busy": live is None and is_busy(folder),
                "output": st.get("output") if status == "done" else None,
                "seconds": st.get("seconds"), "duration": st.get("media", {}).get("duration"),
                "changed": max(p.stat().st_mtime for p in
                               (folder / "ui.json", folder / "job.json") if p.exists())}

    @staticmethod
    def _newer(a: Path, b: Path) -> bool:
        return a.exists() and (not b.exists() or a.stat().st_mtime > b.stat().st_mtime + 2)

    def list(self) -> list[dict]:
        root = default_jobs_root()
        if not root.exists():
            return []
        out = []
        for d in root.iterdir():
            try:
                s = self.summary(d.name) if d.is_dir() else None
            except UserError:
                continue
            if s:
                out.append(s)
        order = {"running": 0, "pausing": 0, "queued": 1}
        return sorted(out, key=lambda s: (order.get(s["status"], 2), s["ahead"], -s["changed"]))

    def detail(self, job: str) -> dict:
        s = self.summary(job)
        if s is None:
            raise UserError("This dub no longer exists.", 404)
        with self.lock:
            live = self._live(job)
            if live and live.status != "queued":
                s["progress"] = live.progress()
                s["warnings"] = list(live.warnings)
                return s
        folder = self.folder(job)
        s["warnings"] = _read_json(folder / "ui.json").get("warnings", [])
        if s["status"] == "done":
            s.update(self._done_detail(job, folder))
        return s

    def _done_detail(self, job: str, folder: Path) -> dict:
        script, st = self.script(job), self.state(job)
        dubbed = [u for u in script.speech() if u.translation and u.render]
        flagged = [u for u in script.speech() if u.flags]
        count: dict[str, int] = {}
        for u in script.speech():
            count[u.speaker] = count.get(u.speaker, 0) + 1
        mix = folder / "out" / "dub_mix.wav"
        ui = _read_json(folder / "ui.json")
        return {"dubbed": len(dubbed), "flagged": len(flagged),
                "fit": sum(1 for u in dubbed if not u.flags),
                "marks": [{"id": u.id, "at": u.start} for u in flagged],
                "voices": [{"id": k, "name": script.speakers[k].name, "lines": n}
                           for k, n in sorted(count.items(), key=lambda t: -t[1])],
                "mix": int(mix.stat().st_mtime) if mix.exists() else None,
                "edited": bool(ui.get("edited")), "uploaded": self._uploaded(st.get("input", "")),
                "next": parts.describe(folder), "parts": self._parts(st),
                "output_exists": Path(st.get("output", "")).is_file(),
                "source_name": LANGUAGES[script.source_lang].name
                if script.source_lang in LANGUAGES else None}

    @staticmethod
    def _parts(state: dict) -> int:
        """How many parts of the film are in the file."""
        try:
            return 1 + len(parts.chain(state.get("options", {}).get("after")))
        except ValueError:
            return 1

    @staticmethod
    def _uploaded(path: str) -> bool:
        return bool(path) and uploads_root().resolve() in Path(path).parents

    def paces(self) -> list[dict]:
        """Of each finished dub on this computer: the services it used, and its working seconds per
        second of film."""
        return [{"engines": s["engines"], "pace": s["seconds"] / s["duration"]} for s in self.list()
                if s["status"] == "done" and s["seconds"] and (s["duration"] or 0) > 60]

    # ---- running -------------------------------------------------------------------------------

    def start(self, path: str, to: str, options: dict, fresh: bool = False,
              check: bool = False) -> str:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise UserError(f"The file {source} was not found.")
        target = resolve(to).code
        given = {k: v for k, v in options.items() if k in OPTION_NAMES and v not in (None, "", [])}
        opts = Options(**{**self.defaults, **given, "target_lang": target})
        if opts.source_lang:
            opts.source_lang = resolve(opts.source_lang).code
        opts.validate()
        job = job_id(source, target, opts.start, opts.length)
        folder = default_jobs_root() / job
        if opts.output:
            own = _read_json(folder / "job.json").get("output")
            opts.output = str(self._check_output(Path(opts.output).expanduser(), own))
        opts.work_dir = str(folder)
        with self.lock:
            if self._live(job):
                raise UserError("This file is already being dubbed.", 409, id=job, status="running")
            if folder.is_dir() and self._request(folder) and not fresh:
                raise UserError("You already started a dub of this file.", 409, id=job,
                                status=self.summary(job)["status"])
            folder.mkdir(parents=True, exist_ok=True)
            self._check_free(folder)
            self._enqueue({"id": job, "input": str(source), "options": opts.to_dict(),
                           "mode": "run", "redo": "prepare" if fresh else None}, check)
        return job

    def carry_on(self, job: str, length: str = "", check: bool = False) -> str:
        """Dub the next part of the film, and join it to this one."""
        folder = self.folder(job)
        with self.lock:
            req = self._request(folder)
            if parts.next_of(job):
                raise UserError("The next part was already started.", 409, id=parts.next_of(job))
            if req is None or not Path(req["input"]).is_file():
                raise UserError("The original file has moved or was deleted. Put it back to carry on.")
            opts = parts.carry_on(folder, parse_time(length))
            opts.validate()
            new = job_id(Path(req["input"]), opts.target_lang, opts.start, opts.length, opts.after)
            opts.work_dir = str(default_jobs_root() / new)
            Path(opts.work_dir).mkdir(parents=True, exist_ok=True)
            self._enqueue({"id": new, "input": req["input"], "options": opts.to_dict(),
                           "mode": "run", "redo": None}, check)
        return new

    @staticmethod
    def _check_output(out: Path, own: str | None) -> Path:
        if out.is_dir():
            raise UserError("Give the new file a name, not just a folder.")
        if not out.parent.is_dir() or not out.is_absolute():
            raise UserError(f"The folder {out.parent} does not exist.")
        if out.suffix.lower() not in (".mkv", ".mp4", ".m4v", ".mov"):
            raise UserError("The new file's name must end in .mkv, .mp4, .m4v or .mov.")
        if out.exists() and str(out) != own:
            raise UserError(f"{out.name} already exists. Choose another name.")
        return out

    def _enqueue(self, spec: dict, check: bool | None = None) -> None:
        """`check`: stop when the lines are translated, for the person to read them; None: as before."""
        folder = default_jobs_root() / spec["id"]
        ui = _read_json(folder / "ui.json")
        ui["check"] = ui.get("check", False) if check is None else check
        done = _read_json(folder / "job.json").get("done", [])
        again = STAGES.index(spec["redo"]) if spec["redo"] else len(STAGES)
        translated = "translate" in done and again > STAGES.index("translate")
        spec["until"] = "translate" if ui["check"] and not translated else "mix"
        ui.update(input=spec["input"], options=spec["options"], status="queued", error=None,
                  needs_setup=False, credits=None, refused=None)
        _write_json(folder / "ui.json", ui)
        live = Live(spec)
        if spec["redo"] != "prepare":       # continuing: what was noted earlier still holds
            live.warnings = list(ui.get("warnings", []))
            live.warned_in = dict(ui.get("warned_in", {}))
        self.queue.append(live)
        self._next()

    def _next(self) -> None:
        with self.lock:
            if self.current or not self.queue or self.closing:
                return
            live = self.current = self.queue.pop(0)
            live.status, live.started = "running", time.time()
        threading.Thread(target=self._run, args=(live,), daemon=True).start()

    def _run(self, live: Live) -> None:
        folder = default_jobs_root() / live.spec["id"]
        outcome: dict | None = None
        try:
            self.close_review()                     # free the graphics card for the dub
            with self.lock:
                live.worker = worker = Worker(folder, live.spec)
                if live.status == "pausing":        # Pause was pressed before it had started
                    worker.send({"cmd": "pause"})
            while (msg := worker.read()) is not None:
                if msg["kind"] in ("result", "paused", "failed", "check"):
                    outcome = msg
                elif "step" in msg:
                    with self.lock:
                        live.on_event(msg)
            worker.proc.wait()
            if outcome is None and live.status == "pausing":
                outcome = {"kind": "paused"}
            if outcome is None:
                outcome = {"kind": "failed", "message":
                           "The dub stopped unexpectedly. " + worker.log_tail()}
        except Exception as e:
            outcome = {"kind": "failed", "message": str(e)}
        finally:
            with self.lock:
                if live.discard:
                    self._remove(folder, live.spec["input"])
                else:
                    ui = _read_json(folder / "ui.json")
                    ui["status"] = {"result": "done"}.get(outcome["kind"], outcome["kind"])
                    ui["error"] = outcome.get("message")
                    ui["needs_setup"] = outcome.get("setup", False)
                    ui["credits"] = outcome.get("credits")
                    ui["refused"] = outcome.get("refused")
                    ui["warnings"] = live.warnings
                    ui["warned_in"] = {w: live.warned_in[w] for w in live.warnings
                                       if w in live.warned_in}
                    if outcome["kind"] == "result":
                        ui["edited"] = False
                    _write_json(folder / "ui.json", ui)
                self.current = None
            self._next()

    def pause(self, job: str) -> None:
        with self.lock:
            live = self._live(job)
            if live in self.queue:
                self.queue.remove(live)
                return
            if live is None or live.status == "pausing":
                return
            live.status = "pausing"
            if live.worker:
                live.worker.send({"cmd": "pause"})
        threading.Thread(target=self._force_pause, args=(live,), daemon=True).start()

    def _force_pause(self, live: Live) -> None:
        """A model busy inside one long call can't be interrupted; the step is redone on resume."""
        end = time.time() + PAUSE_GRACE
        while time.time() < end:
            if self.current is not live:
                return
            time.sleep(0.5)
        if live.worker and self.current is live:
            live.worker.proc.kill()

    def resume(self, job: str) -> None:
        with self.lock:
            if self._live(job):
                return
            folder = self.folder(job)
            self._check_free(folder)
            req = self._request(folder)
            if req is None or not Path(req["input"]).is_file():
                raise UserError("The original file has moved or was deleted, so this dub can't "
                                "continue. Put it back, or start again from its new place.")
            req["options"]["work_dir"] = str(folder)
            self._enqueue({**req, "mode": "run", "redo": None})

    def redo(self, job: str, step: str, check: bool = False, echo: str = "") -> None:
        """Do a step and everything after it again."""
        if step not in STAGES:
            raise UserError("Unknown step.")
        with self.lock:
            if self._live(job):
                raise UserError("Wait until this dub has finished or pause it first.", 409)
            folder = self.folder(job)
            self._check_free(folder)
            if parts.next_of(job) and step not in ("voice", "mix"):
                raise UserError("A later part of the film carries on from this one. Remove that part "
                                "first.", 409)
            req = self._request(folder)
            if req is None or not Path(req["input"]).is_file():
                raise UserError("The original file has moved or was deleted. Put it back first.")
            req["options"]["work_dir"] = str(folder)
            if echo:
                req["options"]["echo"] = echo
                Options(**req["options"]).validate()
            self._enqueue({**req, "mode": "run", "redo": step}, check)
            self._join_later(job)

    def delete(self, job: str) -> None:
        """Remove a dub from the app with its working files. The finished film stays."""
        if parts.next_of(job):
            raise UserError("A later part of the film carries on from this one. Remove that part "
                            "first.", 409)
        with self.lock:
            live = self._live(job)
            if live and live is self.current:
                live.discard = True
                self.pause(job)
                return
            if live:
                self.queue.remove(live)
            folder = self.folder(job)
            self._check_free(folder)
            source = (self._request(folder) or {}).get("input", "")
        if self._review and self._review[0] == job:
            self.close_review()
        self._remove(folder, source)

    def _remove(self, folder: Path, source: str) -> None:
        output = _read_json(folder / "job.json").get("output") or ""
        shutil.rmtree(folder, ignore_errors=True)
        self._scripts.pop(folder / "script.json", None)
        # A dropped file we had to copy is ours to clean up, unless its dub lives next to it.
        if self._uploaded(source) and not (output and Path(output).exists()):
            shutil.rmtree(Path(source).parent, ignore_errors=True)

    # ---- review --------------------------------------------------------------------------------

    def lines(self, job: str) -> dict:
        script = self.script(job)
        if script is None:
            raise UserError("This dub has no lines yet.", 404)
        lang = LANGUAGES[script.target_lang]
        starts = sorted(u.start for u in script.utterances)
        out = []
        for u in script.utterances:
            i = bisect_left(starts, u.end - 1e-6)
            gap = (starts[i] if i < len(starts) else script.duration) - u.end
            spk = script.speakers.get(u.speaker)
            out.append({
                "id": u.id, "start": u.start, "end": u.end, "speaker": u.speaker, "kind": u.kind,
                "text": u.text, "translation": u.translation or "", "flags": u.flags,
                "candidates": [c for c in u.candidates if c != u.translation],
                "edited": u.locked, "emotion": u.emotion, "delivery": u.delivery or "",
                "take": u.render.key if u.render else None,
                # Seconds it has been recording: a page opened meanwhile shows it too.
                "recording": round(time.time() - since, 1)
                if (since := self._recording.get((job, u.id))) else None,
                "budget": round(u.end - u.start + min(max(gap, 0), 0.4), 2),
                "wps": round((spk and spk.words_per_second) or lang.words_per_second, 2)})
        count: dict[str, int] = {}
        for u in script.speech():
            count[u.speaker] = count.get(u.speaker, 0) + 1
        return {"lines": out, "speakers": {k: s.name for k, s in script.speakers.items()},
                "voices": sorted(({"id": k, "name": s.name, "kind": s.kind, "lines": count.get(k, 0)}
                                  for k, s in script.speakers.items()), key=lambda v: -v["lines"]),
                "edited": bool(_read_json(self.folder(job) / "ui.json").get("edited"))}

    @staticmethod
    def _check_free(folder: Path) -> None:
        if is_busy(folder):
            raise UserError(str(Busy()), 409)

    def _edit(self, job: str, finished: bool = True) -> tuple[Path, Script]:
        """A fresh script to change, only while no dub is writing it. Call with the lock held.
        `finished`: only of a finished dub."""
        if self._live(job):
            raise UserError("Wait until this dub has finished before you change it.", 409)
        folder = self.folder(job)
        self._check_free(folder)
        if ("mix" if finished else "translate") not in self.state(job).get("done", []):
            raise UserError("Finish this dub before you change it.", 409)
        return folder, Script.load(folder / "script.json")

    def _mark_edited(self, folder: Path) -> None:
        ui = _read_json(folder / "ui.json")
        if not ui.get("edited"):
            _write_json(folder / "ui.json", {**ui, "edited": True})

    def correct(self, job: str, lines: list[dict], speakers: list[dict]) -> None:
        """Change the script without recording anything: all of it before the voices are recorded,
        and in a finished dub who is who and what keeps its original sound."""
        with self.lock:
            folder, script = self._edit(job, finished=False)
            done = self.state(job)["done"]
            if "mix" in done and any(x.get("kind") not in ("song", "nonverbal") for x in lines):
                raise UserError("Record this line again to change it.", 409)
            try:
                apply_changes(script, lines, speakers)
            except ValueError as e:
                raise UserError(f"{str(e)[:1].upper()}{str(e)[1:]}.") from None
            script.save(folder / "script.json")
            if "mix" in done:
                if lines:
                    self._mark_edited(folder)
            elif "voice" in done and lines:     # the recordings no longer all hold
                state = self.state(job)
                state["done"].remove("voice")
                _write_json(folder / "job.json", state)

    def rename_voice(self, job: str, speaker: str, name: str) -> None:
        with self.lock:
            folder, script = self._edit(job)
            if speaker not in script.speakers or not name.strip():
                raise UserError("Give the voice a name.")
            script.speakers[speaker].name = name.strip()[:60]
            script.save(folder / "script.json")

    def approve(self, job: str, line: str) -> None:
        """The person listened and is happy: the line is no longer worth a listen."""
        with self.lock:
            folder, script = self._edit(job)
            _find(script, line).flags = []
            script.save(folder / "script.json")

    def record(self, job: str, line: str, text: str, speaker: str, emotion: str,
               delivery: str | None = None, new_speaker: str = "") -> None:
        """Store an edited line and record it again in the character's voice."""
        key = (job, line)
        with self.lock:
            if key in self._recording:
                raise UserError("This line is already being recorded.", 409)
            self._recording[key] = time.time()
        try:
            self._record(job, line, text, speaker, emotion, delivery, new_speaker)
        finally:
            with self.lock:
                del self._recording[key]

    def _record(self, job: str, line: str, text: str, speaker: str, emotion: str,
                delivery: str | None, new_speaker: str) -> None:
        text = re.sub(r"\s+", " ", text).strip()
        if not re.search(r"\w", text):
            raise UserError("Type what the character should say.")
        if emotion not in ("original", "calmer", "stronger"):
            raise UserError("Unknown emotion.")
        with self._review_lock:
            with self.lock:
                if self.current:
                    raise UserError("Another dub is running and needs the voice engine. "
                                    "Re-record this line when it has finished or is paused.", 409)
                folder, script = self._edit(job)
                u = _find(script, line)
                if speaker not in script.speakers and not new_speaker.strip():
                    raise UserError("Unknown voice.")
                before = json.dumps(script.to_dict())
                delivery = u.delivery if delivery is None else delivery.strip()[:200]
                was = (u.translation, u.speaker, u.emotion, u.delivery)
                apply_changes(script, [{"id": line, "text": text, "emotion": emotion,
                                        "speaker": new_speaker.strip()[:60] or speaker,
                                        "delivery": delivery, "kind": "speech"}], [])
                speaker = u.speaker
                if was == (u.translation, u.speaker, u.emotion, u.delivery) and u.render:
                    u.take += 1             # same words again: ask for another take
                script.save(folder / "script.json")
            reply = None
            try:
                worker = self._review_worker(job, folder)
                worker.send({"cmd": "render", "id": line})
                while (msg := worker.read()) is not None:
                    if msg["kind"] in ("rendered", "render_error", "failed"):
                        reply = msg
                        break
            finally:
                ok = reply is not None and reply["kind"] == "rendered"
                with self.lock:
                    # Other lines may have been approved or renamed meanwhile: change only this one.
                    script = Script.load(folder / "script.json")
                    u = _find(script, line)
                    if ok:
                        u.render = Render(**reply["line"]["render"])
                        u.flags, u.locked = reply["line"]["flags"], True
                        heard = Speaker(**reply["speaker"])
                        spk = script.speakers[speaker]
                        spk.words_per_second = heard.words_per_second
                        spk.voice_ref = heard.voice_ref
                        spk.voice_ref_seconds = heard.voice_ref_seconds
                    else:
                        was = Script.from_dict(json.loads(before))
                        script.utterances[script.utterances.index(u)] = _find(was, line)
                        if speaker not in was.speakers:
                            script.speakers.pop(speaker, None)
                    script.save(folder / "script.json")
                    if ok:
                        self._mark_edited(folder)
            if not ok:
                self._close_review_worker()
                raise UserError("Recording this line failed: "
                                + (reply or {}).get("message", "the voice engine stopped."), 500)
            self._arm_idle_timer()

    def _review_worker(self, job: str, folder: Path) -> Worker:
        if self._review_timer:
            self._review_timer.cancel()
        if self._review and (self._review[0] != job or self._review[1].proc.poll() is not None):
            self._close_review_worker()
        if not self._review:
            req = self._request(folder)
            req["options"]["work_dir"] = str(folder)
            self._review = (job, Worker(folder, {**req, "mode": "review"}))
        return self._review[1]

    def _arm_idle_timer(self) -> None:
        self._review_timer = threading.Timer(REVIEW_IDLE, self.close_review)
        self._review_timer.daemon = True
        self._review_timer.start()

    def _close_review_worker(self) -> None:
        if self._review:
            self._review[1].stop()
            self._review = None

    def close_review(self) -> None:
        with self._review_lock:
            self._close_review_worker()

    def update_file(self, job: str) -> None:
        """Mix the edited lines into the film again."""
        with self.lock:
            if any(j == job for j, _ in self._recording):
                raise UserError("A line is still being recorded. Update the file when it is done.",
                                409)
            folder, _ = self._edit(job)
            req = self._request(folder)
            if not Path(req["input"]).is_file():
                raise UserError("The original file has moved or was deleted. Put it back to update "
                                "the dub.")
            req["options"]["work_dir"] = str(folder)
            self._enqueue({**req, "mode": "run", "redo": "mix"})
            self._join_later(job)

    def _join_later(self, job: str) -> None:
        """The later parts are joined to this one: their file changes too."""
        while (job := parts.next_of(job)) and not self._live(job) \
                and parts.is_done(self.state(job)):
            later = self._request(self.folder(job))
            later["options"]["work_dir"] = str(self.folder(job))
            self._enqueue({**later, "mode": "run", "redo": "mix"})

    # ---- shutdown ------------------------------------------------------------------------------

    def close(self) -> bool:
        """Pause everything. True if a dub was running."""
        with self.lock:
            self.closing = True
            live = self.current
            if live:
                live.status = "pausing"
        if live and live.worker:
            live.worker.stop(grace=15)
            for _ in range(20):             # let the reader thread note the pause
                if self.current is None:
                    break
                time.sleep(0.1)
        self.close_review()
        return live is not None


def _find(script: Script, line: str) -> Utterance:
    u = next((x for x in script.utterances if x.id == line), None)
    if u is None:
        raise UserError("This line no longer exists.", 404)
    return u
