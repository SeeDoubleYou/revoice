"""Dubbing a film in parts: first a stretch of it, later the rest, and one film in the end.

A part that carries on names the part before it (`Options.after`). It starts where that one can be cut
between two lines, knows its characters and their voices, and when it is mixed, all parts so far are
written as one film. Nothing in an earlier part is made again.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import fields, replace as with_changes
from pathlib import Path

import numpy as np

from . import media
from .atomic import read_text
from .options import Options, format_time
from .script import Script, Speaker

CROSSFADE = 0.05        # seconds two parts share where they meet
SHORT_REF = 10.0        # seconds; a voice sample shorter than this may be replaced by a better one


def default_jobs_root() -> Path:
    return Path(os.environ.get("REVOICE_HOME", Path.home() / ".revoice")) / "jobs"


def state_of(folder: Path) -> dict:
    try:
        return json.loads(read_text(folder / "job.json"))
    except (OSError, ValueError):
        return {}


def _after(state: dict) -> str | None:
    return state.get("options", {}).get("after")


def is_done(state: dict) -> bool:
    return "mix" in state.get("done", [])


def chain(after: str | None) -> list[Path]:
    """The finished parts up to and including `after`, the first one first."""
    out: list[Path] = []
    while after:
        folder = default_jobs_root() / after
        state = state_of(folder)
        if folder in out or not is_done(state):
            raise ValueError("The part of the film before this one was removed or is not finished, "
                             "so this part can't carry on from it.")
        out.insert(0, folder)
        after = _after(state)
    return out


def next_of(job: str) -> str | None:
    """The part that carries on from `job`, if there is one."""
    root = default_jobs_root()
    for folder in root.iterdir() if root.exists() else []:
        if folder.name != job and _after(state_of(folder)) == job:
            return folder.name
        # Waiting in the app's queue: the pipeline has not written its own notes yet.
        try:
            ui = json.loads(read_text(folder / "ui.json"))
        except (OSError, ValueError):
            continue
        if folder.name != job and _after(ui) == job:
            return folder.name
    return None


def start_of(state: dict) -> float:
    return state.get("options", {}).get("start") or 0.0


def film_length(state: dict) -> float:
    return state.get("film_duration") or media.probe(state["input"]).duration


def join_point(folder: Path) -> float:
    """Where the next part starts, in seconds of the film: the last moment nobody speaks. A line the
    end of this part cut through goes to the next part, whole."""
    state, script = state_of(folder), Script.load(folder / "script.json")
    length = state["media"]["duration"]
    busy = sorted((u.start, max(u.end, u.start + (u.render.duration if u.render else 0.0)))
                  for u in script.utterances)
    gaps, at = [], 0.0
    for a, b in busy:
        if a > at:
            gaps.append((at, a))
        at = max(at, b)
    points = [((a + b) / 2, b - a) for a, b in gaps]
    if length > at:
        points.append((length - min((length - at) / 2, 0.5), length - at))
    points = [(p, size) for p, size in points if p > max(length - 60, length / 2)]
    good = [p for p, size in points if size >= 0.4]
    if good:
        point = good[-1]
    elif points:
        point = max(points, key=lambda x: x[1])[0]
    else:
        point = length
    return round(start_of(state) + min(point, length - 2 * CROSSFADE), 3)


def carry_on(folder: Path, length: float | None = None) -> Options:
    """The options of the part after `folder`: the same services and subtitles, from where it can
    be joined."""
    state = state_of(folder)
    if not is_done(state):
        raise ValueError("Finish this part first; the next one carries on from it.")
    known = {f.name for f in fields(Options)}
    before = Options(**{k: v for k, v in state["options"].items() if k in known})
    start, film = join_point(folder), film_length(state)
    if not before.is_part or start_of(state) + state["media"]["duration"] > film - 1:
        raise ValueError("This film is dubbed to the end; there is nothing left to do.")
    if length is not None and start + length > film - 1:
        length = None
    # The names of the services that did the work, so that all parts sound alike.
    used = {k: v for k, v in state.get("engines", {}).items()
            if k in ("separator", "transcriber", "translator", "voice")}
    return with_changes(before, start=start, length=length, after=folder.name, output=None,
                        work_dir=None, **used)


def latest(film: Path, lang: str) -> Path | None:
    """The part of this film that was started last."""
    root, found = default_jobs_root(), []
    for folder in root.iterdir() if root.exists() else []:
        state = state_of(folder)
        o = state.get("options", {})
        if state.get("input") == str(film) and o.get("target_lang") == lang and \
                (o.get("start") is not None or o.get("length") is not None):
            found.append((state.get("created", 0), folder))
    return max(found)[1] if found else None


# ---- the same characters -----------------------------------------------------------------------


def characters(before: Path, folder: Path) -> dict[str, Speaker]:
    """Everyone in the earlier parts, with their names and voice samples, for the job in `folder`."""
    out = {}
    for spk in Script.load(before / "script.json").speakers.values():
        spk.known = True
        if spk.voice_ref:
            ref = before / spk.voice_ref
            (folder / "voices").mkdir(exist_ok=True)
            for f in ref.parent.glob(f"{ref.stem}.*wav"):       # also what engines made of it
                shutil.copy2(f, folder / "voices" / f.name)
            spk.voice_ref = str(Path("voices") / ref.name)
        out[spk.id] = spk
    return out


Introduction = list[tuple[float, float, str]]       # where in the sound which known speaker talks


def introduce(dialogue: Path, speakers: dict[str, Speaker], folder: Path,
              out: Path) -> tuple[float, Introduction]:
    """The dialogue with a sample of every known voice in front. Whoever tells the voices apart then
    gives a character the same label in the sample and in the film. Returns how much was put in
    front, and who speaks where in it."""
    sr, parts, spans, at = 24_000, [], [], 0.0
    pause = np.zeros((int(1.5 * sr), 1), np.float32)
    for spk in speakers.values():
        if not spk.voice_ref or spk.voice_ref_seconds < 1.0:
            continue
        x = media.load_audio(folder / spk.voice_ref, channels=1, sr=sr, start=0, end=15)
        spans.append((at, at + len(x) / sr, spk.id))
        parts += [x, pause]
        at += (len(x) + len(pause)) / sr
    media.save_audio(out, np.concatenate([*parts, media.load_audio(dialogue, channels=1, sr=sr)]),
                     sr=sr)
    return at, spans


def recognise(heard: Introduction, intro: Introduction, known: set[str]) -> dict[str, str]:
    """For every label in `heard`: the known speaker whose sample it was given to, or for someone new
    an id nobody has yet."""
    names: dict[str, str] = {}
    for label in dict.fromkeys(x[2] for x in heard):
        shared: dict[str, float] = {}
        for a, b, spk in intro:
            shared[spk] = sum(max(0.0, min(b, e) - max(a, s)) for s, e, x in heard if x == label)
        best = max(shared, key=shared.get, default=None)
        if best is not None and shared[best] >= 0.5:
            names[label] = best
            continue
        new, n = label, 2
        while new in known or new in names.values():
            new, n = f"{label}_{n}", n + 1
        names[label] = new
    return names


# ---- one film ----------------------------------------------------------------------------------


def join_audio(pieces: list[tuple[Path, float | None]], out: Path) -> Path:
    """Sound files one after the other, each up to the given number of seconds, with a short
    crossfade that keeps every piece in its place."""
    cmd, graph = ["ffmpeg", "-v", "error", "-nostdin", "-y"], []
    for i, (path, seconds) in enumerate(pieces):
        cmd += ["-i", str(path)]
        end = f"=end={seconds + CROSSFADE:.6f}" if seconds is not None else ""
        graph.append(f"[{i}:a]atrim{end}[p{i}]" if end else f"[{i}:a]anull[p{i}]")
    last = "p0"
    for i in range(1, len(pieces)):
        graph.append(f"[{last}][p{i}]acrossfade=d={CROSSFADE}:c1=tri:c2=tri[j{i}]")
        last = f"j{i}"
    media.run([*cmd, "-filter_complex", ";".join(graph), "-map", f"[{last}]", "-c:a", "pcm_f32le",
               "-rf64", "auto", str(out)])
    return out


def describe(folder: Path) -> dict:
    """For the app: what can follow this part."""
    state = state_of(folder)
    follower = next_of(folder.name)
    if follower:
        return {"id": follower}
    try:
        start = carry_on(folder).start
    except (ValueError, OSError, KeyError, media.MediaError):
        return {}
    return {"start": start, "at": format_time(start), "left": film_length(state) - start}
