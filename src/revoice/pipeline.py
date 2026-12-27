"""The dubbing pipeline: `dub(file, "nl").run()` turns a video into a new file with a dubbed track.

Each step saves what it made in the job directory and marks itself done, so a stopped run picks up
where it left off, and a single changed line re-renders alone (renders are keyed by their inputs).
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass, field, replace as with_changes
from pathlib import Path

import numpy as np

from . import dsp, engines, media, parts
from .atomic import read_text, replace
from .events import Event, Listener, Progress
from .languages import LANGUAGES, from_container_tag, resolve
from .lock import JobLock
from .parts import default_jobs_root
from .options import LOUDNESS_PRESETS, Options, format_time
from .script import Render, Script, Speaker, Utterance, Word
from .subtitles import Cue, cut_cues, find_subtitles, overlapping_text, read_srt, subtitle_language, write_srt

SR = media.SR
STAGES = ["prepare", "separate", "transcribe", "translate", "voice", "mix"]
ENGINES_OF = {"separate": ["separator"], "transcribe": ["transcriber", "diarizer"],
              "translate": ["translator"], "voice": ["voice"]}


def job_id(input_path: Path, target_lang: str, start: float | None = None,
           length: float | None = None, after: str | None = None) -> str:
    """Folder name of a job: the same file (or part of it) and language always map to the same job."""
    st = input_path.stat()
    key = f"{input_path}|{st.st_size}|{int(st.st_mtime)}|{target_lang}"
    if start is not None or length is not None:
        key += f"|{start or 0:.3f}+{length or 0:.3f}"
    if after:
        key += f"|{after}"
    slug = re.sub(r"[^A-Za-z0-9]+", "-", input_path.stem).strip("-")[:40] or "job"
    return f"{slug}-{target_lang}-{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def output_path(input_path: Path, options: Options, duration: float | None = None) -> Path:
    """Where the new file goes when nobody chose a name."""
    part = ""
    if options.is_part:
        start = options.start or 0.0
        end = start + options.length if options.length is not None else duration
        if duration and end:
            end = min(end, duration)
        name = lambda t: format_time(t).replace(":", ".")  # noqa: E731  (no colons on Windows)
        part = f" {name(start)}-{name(end) if end else 'end'}"
    return media.output_path_for(input_path, options.target_lang, part)


def check_part(options: Options, duration: float) -> None:
    if options.start is not None and duration and options.start >= duration:
        raise ValueError(f"The part starts at {format_time(options.start)}, but this film is only "
                         f"{format_time(duration)} long.")


def free_gpu_memory() -> None:
    """Hand graphics memory PyTorch keeps for itself back to the other models. The voice engine is
    another process, so on a small card it would otherwise run out."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return
    gc.collect()
    torch.cuda.empty_cache()


def detect_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Result:
    output: Path | None         # None: stopped after an earlier step, as asked
    job_dir: Path
    lines: int
    dubbed: int
    flagged: int
    speakers: int
    seconds: float
    engines: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


class Job:
    """One dub of one file into one language. Create with `dub()`; call `run()`."""

    def __init__(self, input_path: str | os.PathLike, options: Options,
                 listeners: list[Listener] | None = None):
        self.input = Path(input_path).expanduser().resolve()
        if not self.input.is_file():
            raise FileNotFoundError(self.input)
        options.target_lang = resolve(options.target_lang).code
        if options.source_lang:
            options.source_lang = resolve(options.source_lang).code
        options.validate()
        self.options = options
        self.progress = Progress(listeners)
        self.dir = Path(options.work_dir) if options.work_dir else \
            default_jobs_root() / job_id(self.input, options.target_lang,
                                           options.start, options.length, options.after)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "job.json"
        self.state = self._load_state()
        self.warnings: list[str] = []
        self.device = detect_device(options.device)
        self.ctx = engines.Context(options=options, job_dir=self.dir, progress=self.progress,
                                   device=self.device)
        # Test hook and power-user hook: pass engine instances to skip automatic choice.
        self.engine_overrides: dict[str, engines.Engine] = {}
        self._review_voice: engines.VoiceEngine | None = None
        self.lock = JobLock(self.dir)

    # ---- job bookkeeping -----------------------------------------------------------------------

    def _load_state(self) -> dict:
        if self.state_path.exists():
            return json.loads(read_text(self.state_path))
        return {"input": str(self.input), "created": time.time(), "done": [], "engines": {}}

    def _save_state(self) -> None:
        self.state["options"] = self.options.to_dict()
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=1))
        replace(tmp, self.state_path)

    def _done(self, stage: str) -> bool:
        return stage in self.state["done"]

    def _mark(self, stage: str) -> None:
        if stage not in self.state["done"]:
            self.state["done"].append(stage)
        self._save_state()

    def reset_from(self, stage: str) -> None:
        """Forget `stage` and everything after it, so the next run redoes them."""
        i = STAGES.index(stage)
        self.state["done"] = [s for s in self.state["done"] if STAGES.index(s) < i]
        for s in STAGES[i:]:        # done anew: the choice of service is open again
            for kind in ENGINES_OF.get(s, ()):
                self.state["engines"].pop(kind, None)
        if i <= STAGES.index("translate"):
            shutil.rmtree(self.dir / "answers", ignore_errors=True)
        self._save_state()

    @property
    def script_path(self) -> Path:
        return self.dir / "script.json"

    def script(self) -> Script:
        return Script.load(self.script_path)

    def _warn(self, step: str, msg: str) -> None:
        self.warnings.append(msg)
        self.progress.warn(step, msg)

    def _engine(self, stage: str, step: str, lang: str | None = None):
        if stage in self.engine_overrides:
            eng = self.engine_overrides[stage]
            self.state["engines"][stage] = eng.name
            return eng
        requested = getattr(self.options, stage)
        cls, notes = engines.choose(stage, requested, self.options.quality, lang, self.ctx)
        order = [] if requested != "auto" else engines.PREFERENCE[self.options.quality][stage]
        began = self.state["engines"].get(stage)
        if began in order and order.index(began) < order.index(cls.name):
            why = next((n for n in notes if n.startswith(f"{began}:")), began)
            raise engines.EngineUnavailable(
                f"This dub began with '{began}' for {stage} and does not switch to a lesser one "
                f"halfway. To go on: {why}")
        if cls.tier == "fallback":
            better = f" Better options: {'; '.join(notes)}" if notes else ""
            self._warn(step, f"Using '{cls.name}' for {stage}: {cls.description}.{better}")
        self.state["engines"][stage] = cls.name
        return cls(self.ctx)

    # ---- run -----------------------------------------------------------------------------------

    def run(self, until: str = "mix") -> Result:
        """Do every step that is not done yet, up to and including `until`."""
        with self.lock:
            return self._run(STAGES[: STAGES.index(until) + 1])

    def _run(self, stages: list[str]) -> Result:
        started = time.monotonic()
        media.require_ffmpeg()
        if self._done("translate") and self._nothing_translated():
            self.reset_from("translate")        # e.g. a key was added after an earlier try
        for stage in stages:
            if self._done(stage):
                self.progress.skip(stage, "already done (resumed)")
                continue
            self.progress.emit(stage, 0.0)
            stage_started = time.monotonic()
            try:
                getattr(self, f"_stage_{stage}")()
            finally:
                free_gpu_memory()
                # working time over all runs of this job, pauses excluded
                self.state["seconds"] = round(self.state.get("seconds", 0.0)
                                              + time.monotonic() - stage_started, 1)
                self._save_state()
            self._mark(stage)
            self.progress.emit(stage, 1.0)
        s = self.script() if self.script_path.exists() else Script()
        out = Path(self.state["output"]) if stages[-1] == "mix" else None
        res = Result(output=out, job_dir=self.dir, lines=len(s.utterances),
                     dubbed=sum(1 for u in s.utterances if u.dubbed and u.render),
                     flagged=sum(1 for u in s.utterances if u.flags),
                     speakers=len({u.speaker for u in s.speech()}), seconds=time.monotonic() - started,
                     engines=dict(self.state["engines"]), warnings=self.warnings)
        if out:
            self.progress.emit("mix", 1.0, f"wrote {out}", kind="done", output=str(out))
        return res

    # ---- 1. prepare ----------------------------------------------------------------------------

    @property
    def source(self) -> Path:
        """The film being dubbed: the input, or the part cut out of it."""
        return Path(self.state.get("source") or self.input)

    def _nothing_translated(self) -> bool:
        speech = self.script().speech() if self.script_path.exists() else []
        return bool(speech) and not any(u.translation for u in speech)

    def _check_can_translate(self, subs: dict[str, Path]) -> None:
        """Without a translator the subtitles are the translation, so there must be some. Checked
        first, before the slow steps."""
        if "translator" in self.engine_overrides:
            return
        cls, _ = engines.choose("translator", self.options.translator, self.options.quality,
                                None, self.ctx)
        if cls is not engines.SubtitleHintTranslator:
            return
        lang = LANGUAGES[self.options.target_lang]
        path = subs.get(lang.code)
        if path and read_srt(path):
            return
        found = f"The {lang.name} subtitles have no lines in this part" if path else \
            f"There are no {lang.name} subtitles for this film"
        raise engines.EngineUnavailable(
            f"{found} and no translator is set up, so there is nothing to translate with. Add a "
            f"Claude API key in the app's Settings (or set ANTHROPIC_API_KEY), or add "
            f"{lang.name} subtitles (name them {self.input.stem}.{lang.code}.srt).")

    def _stage_prepare(self) -> None:
        film = media.probe(self.input)
        check_part(self.options, film.duration)
        parts.chain(self.options.after)         # fails early when the part before is gone
        self.state["film_duration"] = film.duration
        subs = self._find_subs(film)
        self._check_can_translate(subs)
        self.state["subtitles"] = {k: str(v) for k, v in subs.items()}
        self.state.pop("source", None)
        if self.options.is_part:
            self.progress.emit("prepare", 0.1, "cutting out the part to dub")
            aside, cut = self.dir / "part.tmp.mkv", self.dir / "part.mkv"
            media.cut(self.input, aside, self.options.start or 0.0, self.options.length)
            replace(aside, cut)
            self.state["source"] = str(cut)
        info = media.probe(self.source) if self.options.is_part else film
        stream = media.pick_audio_stream(info, self.options.source_lang)
        tag_lang = from_container_tag(stream.language)
        self.state["media"] = {"duration": info.duration, "audio_stream": stream.index,
                               "audio_channels": stream.channels,
                               "audio_lang": tag_lang.code if tag_lang else None,
                               "has_video": info.has_video}
        self.progress.emit("prepare", 0.6, f"decoding audio track {stream.index}")
        if self.options.is_part:
            # From the film, not from the part: older versions of ffmpeg put the part's sound 21 ms
            # late, and in the joined film it has to run on without a shift.
            nth = info.of("audio").index(stream)
            start, length = self.options.start or 0.0, self.options.length
            audio = media.load_audio(self.input, stream=film.of("audio")[nth].index, channels=2,
                                     start=start, end=start + length if length else None)
        else:
            audio = media.load_audio(self.source, stream=stream.index, channels=2)
        media.save_audio(self.dir / "audio" / "original.wav", audio)
        if subs:
            self.progress.info("prepare", "subtitles found: " + ", ".join(sorted(subs)))

    def _find_subs(self, info: media.MediaInfo) -> dict[str, Path]:
        (self.dir / "subs").mkdir(exist_ok=True)        # tracks inside the film are saved here
        # Never take our own earlier dub script as a hint.
        subs = find_subtitles(self.input, info, self.dir / "subs",
                              ignore=self.state.get("sidecar"))
        for extra in self.options.subs:
            p = Path(extra)
            lang = subtitle_language(p) or self.options.target_lang
            subs[lang] = p
        if self.options.is_part:
            start = self.options.start or 0.0
            end = start + self.options.length if self.options.length is not None else float("inf")
            subs = {lang: write_srt(cut_cues(read_srt(p), start, end),
                                    self.dir / "subs" / f"part.{lang}.srt")
                    for lang, p in subs.items()}
        return subs

    # ---- 2. separate ---------------------------------------------------------------------------

    def _stage_separate(self) -> None:
        sep = self._engine("separator", "separate")
        self.progress.emit("separate", 0.02, f"using {sep.name}")
        stems = sep.separate(self.dir / "audio" / "original.wav", self.dir / "stems")
        self.state["stems"] = {"dialogue": str(stems.dialogue), "background": str(stems.background)}

    # ---- 3. transcribe -------------------------------------------------------------------------

    def _source_lang_hint(self) -> str | None:
        return self.options.source_lang or self.state["media"].get("audio_lang")

    def _stage_transcribe(self) -> None:
        dialogue = Path(self.state["stems"]["dialogue"])
        src_hint = self._source_lang_hint()
        subs = {k: Path(v) for k, v in self.state.get("subtitles", {}).items()}
        tr = self.engine_overrides.get("transcriber")
        if tr is None:
            tr = self._engine("transcriber", "transcribe")
            if isinstance(tr, engines.SubtitleTranscriber):
                tr.srt = subs.get(src_hint) if src_hint else _pick_source_sub(subs, self.options)
        self.state["engines"]["transcriber"] = tr.name
        self.progress.emit("transcribe", 0.02, f"using {tr.name}")
        # A later part: put the voices of the characters we know in front, to recognise them.
        before = parts.chain(self.options.after)
        known = parts.characters(before[-1], self.dir) if before else {}
        intro_seconds, intro, introduced = 0.0, [], dialogue
        if known:
            introduced = self.dir / "tmp" / "introduced.wav"
            intro_seconds, intro = parts.introduce(dialogue, known, self.dir, introduced)
        labels = known and tr.labels_speakers
        transcript = tr.transcribe(introduced if labels else dialogue, src_hint)
        if labels:
            names = parts.recognise([(s.start, s.end, s.speaker) for s in transcript.segments
                                     if s.speaker], intro, set(known))
            transcript.segments = [
                engines.Segment(s.start - intro_seconds, s.end - intro_seconds, s.text,
                                [(w, a - intro_seconds, b - intro_seconds) for w, a, b in s.words],
                                names.get(s.speaker, s.speaker))
                for s in transcript.segments if s.start >= intro_seconds - 0.5]
        source = transcript.language or src_hint
        if not source:
            raise RuntimeError("Could not tell the source language; pass --from (e.g. --from en)")
        source = resolve(source).code
        if source == self.options.target_lang:
            raise RuntimeError(f"The audio is already in {LANGUAGES[source].name}. Pick another "
                               "--to language, or --from if detection was wrong.")

        # Speakers.
        turns: list[tuple[float, float, str]] = []
        if not transcript.has_speakers:
            dia = self.engine_overrides.get("diarizer") or self._engine("diarizer", "transcribe")
            self.state["engines"]["diarizer"] = dia.name
            self.progress.emit("transcribe", 0.75, f"telling voices apart ({dia.name})")
            turns = dia.diarize(introduced)
            if known and turns:
                names = parts.recognise(turns, intro, set(known))
                turns = [(a - intro_seconds, b - intro_seconds, names[x]) for a, b, x in turns
                         if b > intro_seconds]
        else:
            self.state["engines"]["diarizer"] = "transcript"

        script = Script(source_lang=source, target_lang=self.options.target_lang,
                        duration=self.state["media"]["duration"], speakers=known)
        if known:
            introduced.unlink(missing_ok=True)
            earlier = Script.load(before[-1] / "script.json")
            script.glossary, script.address = earlier.glossary, earlier.address
            script.before = [f"{earlier.speaker(u.speaker).name}: {u.translation}"
                             for u in earlier.speech() if u.translation][-15:]
        for seg in _split_by_speaker(transcript.segments, turns):
            if not seg.text.strip():
                continue
            spk = seg.speaker or "S1"
            start, end = _line_span(seg, script.duration)
            utt = Utterance(id=str(len(script.utterances) + 1), start=round(start, 3),
                            end=round(end, 3), speaker=spk, text=seg.text.strip(),
                            words=[Word(w, round(s, 3), round(e, 3)) for w, s, e in seg.words])
            script.speaker(spk)
            script.utterances.append(utt)

        # Subtitle hints for the target language.
        hint_path = subs.get(self.options.target_lang)
        if hint_path:
            cues = read_srt(hint_path)
            for u in script.utterances:
                u.hint = overlapping_text(cues, u.start, u.end) or None

        self._classify_lines(script, dialogue)
        self._build_voice_refs(script, dialogue)
        script.save(self.script_path)
        n_speech = len(script.speech())
        n_voices = len({u.speaker for u in script.speech()})
        self.progress.info("transcribe", f"{n_speech} lines, {n_voices} "
                                         f"voice{'' if n_voices == 1 else 's'}, "
                                         f"source {LANGUAGES[source].name}")

    def _classify_lines(self, script: Script, dialogue: Path) -> None:
        """Mark sung lines (kept in the original language in v1) and non-verbal sounds."""
        bg_path = Path(self.state["stems"]["background"])
        for i, u in enumerate(script.utterances):
            if not re.search(r"\w", u.text) or re.fullmatch(
                    r"(?i)[\s,.!?-]*((ha|he|hah|heh|hm+|uh+|um+|ah+|oh+|oo+h|aw+|ugh|whoa)[\s,.!?-]*)+",
                    u.text):
                u.kind = "nonverbal"
                continue
            voice = media.load_audio(dialogue, channels=1, sr=16_000, start=u.start, end=u.end)
            bg = media.load_audio(bg_path, channels=1, sr=16_000, start=u.start, end=u.end)
            if dsp.looks_sung(voice[:, 0], bg[:, 0], 16_000, u.text):
                u.kind = "song"
            if i % 20 == 0:
                self.progress.emit("transcribe", 0.85 + 0.1 * i / max(1, len(script.utterances)))

    def _build_voice_refs(self, script: Script, dialogue: Path) -> None:
        """Per speaker, the cleanest 20 to 90 s of their speech: lines of 2 to 12 s with the least
        music and effects underneath, joined with short pauses."""
        bg_path = Path(self.state["stems"]["background"])
        by_spk: dict[str, list[tuple[float, Utterance]]] = {}
        for u in script.speech():
            if not 1.0 <= u.duration <= 15.0:
                continue
            v = media.load_audio(dialogue, channels=1, start=u.start, end=u.end)
            b = media.load_audio(bg_path, channels=1, start=u.start, end=u.end)
            clean = dsp.active_rms_db(v, SR) - dsp.rms_db(b)        # higher = cleaner
            by_spk.setdefault(u.speaker, []).append((clean, u))
        for spk_id, spk in script.speakers.items():
            if spk.voice_ref_seconds >= parts.SHORT_REF:
                continue            # from an earlier part: the voice stays as it was
            cands = sorted(by_spk.get(spk_id, []), key=lambda t: -t[0])
            if not cands:   # very short parts: use whatever they said
                cands = [(0.0, u) for u in script.speech() if u.speaker == spk_id]
            clips, total = [], 0.0
            for _, u in cands:
                a = media.load_audio(dialogue, channels=1, start=u.start, end=u.end)
                clips += [dsp.fade(a, SR), np.zeros((int(0.3 * SR), 1), np.float32)]
                total += u.duration
                if total >= 90:
                    break
            if not clips or total <= spk.voice_ref_seconds:
                continue
            ref = np.concatenate(clips)
            ref *= 10 ** ((-20 - dsp.active_rms_db(ref, SR)) / 20)     # -20 dBFS speech level
            rel = Path("voices") / f"{_safe(spk_id)}.wav"
            media.save_audio(self.dir / rel, np.clip(ref, -1, 1))
            spk.voice_ref, spk.voice_ref_seconds = str(rel), round(total, 1)

    # ---- 4. translate --------------------------------------------------------------------------

    def _stage_translate(self) -> None:
        script = self.script()
        self._check_can_translate({k: Path(v) for k, v in
                                   self.state.get("subtitles", {}).items()})
        tr = self._engine("translator", "translate")
        self.progress.emit("translate", 0.02, f"using {tr.name}")
        if not script.cast:
            try:
                answer = tr.who_speaks(script)
                if answer:
                    self._recast(script, answer)
                    script.cast = True
                    script.save(self.script_path)
            except engines.OutOfCredits:
                raise
            except Exception as e:
                script = self.script()
                self._warn("translate", f"could not check who says what: {e}")
        try:
            names = tr.name_speakers(script)
        except engines.OutOfCredits:
            raise
        except Exception as e:  # naming is a nicety; never fail the run on it
            names = {}
            self._warn("translate", f"could not name characters: {e}")
        for spk_id, name in names.items():
            spk = script.speakers.get(spk_id)
            if spk is None or not name or not spk.name.startswith("Speaker "):
                continue
            same = next((s for s in script.speakers.values() if s.known and s.name == name), None)
            if same and not spk.known:          # an old friend who was not recognised by voice
                for u in script.utterances:
                    if u.speaker == spk_id:
                        u.speaker = same.id
                del script.speakers[spk_id]
            else:
                spk.name = name
        todo = [u for u in script.speech() if not u.locked and not u.translation]
        if todo:
            reqs = [self._line_request(script, u) for u in todo]
            cands = tr.translate(script, reqs)
            for u in todo:
                u.candidates = cands.get(u.id, [])
                u.translation = self._pick_candidate(script, u, u.candidates)
                if not u.translation and not any(f.startswith("untranslated") for f in u.flags):
                    u.flags.append("untranslated: original voice kept")
        script.save(self.script_path)
        if self._nothing_translated():
            raise RuntimeError("None of the lines got a translation, so there is nothing to dub. "
                               + ("The subtitles don't line up with what is said; a Claude API key "
                                  "in Settings translates without them."
                                  if isinstance(tr, engines.SubtitleHintTranslator) else
                                  f"The translator ({tr.name}) returned no lines; try again."))
        self._translator = tr

    def _recast(self, script: Script, answer: dict) -> None:
        """Give every line to the person who says it, and cut lines two people share."""
        splits = {str(s["id"]): s["parts"] for s in answer.get("splits", [])}
        who = {str(x["id"]): x["who"].strip() for x in answer.get("lines", [])}
        lines: list[Utterance] = []
        for u in script.utterances:
            pieces = _cut_line(u, splits.get(u.id, []))
            for piece, name in pieces or [(u, who.get(u.id, ""))]:
                who[piece.id] = name
                lines.append(piece)
            if pieces:
                hint = self.state.get("subtitles", {}).get(self.options.target_lang)
                cues = read_srt(Path(hint)) if hint else []
                for piece, _ in pieces:
                    piece.hint = overlapping_text(cues, piece.start, piece.end) or None
        script.utterances = lines
        # Each person keeps the label that most of their lines had, if nobody else has more of it.
        share: dict[tuple[str, str], float] = {}
        for u in lines:
            if who.get(u.id):
                k = (who[u.id], u.speaker)
                share[k] = share.get(k, 0.0) + u.duration
        ids = {s.name: s.id for s in script.speakers.values() if s.known}
        for (name, label), _ in sorted(share.items(), key=lambda x: -x[1]):
            if name not in ids and label not in ids.values() and \
                    not script.speakers[label].known:
                ids[name] = label
        kinds = {p["name"].strip(): p["kind"] for p in answer.get("people", [])}
        n = 0
        for name in dict.fromkeys(name for name, _ in share):
            while name not in ids:
                if f"speaker_{n}" not in script.speakers:
                    ids[name] = f"speaker_{n}"
                n += 1
            spk = script.speaker(ids[name])
            spk.name = name
            if not spk.kind and kinds.get(name, "unclear") not in ("unclear", "singer"):
                spk.kind = kinds[name]
        for u in lines:
            if who.get(u.id):
                u.speaker = ids[who[u.id]]
                if kinds.get(who[u.id]) == "singer" and u.kind == "speech":
                    u.kind = "song"     # sung lines the ear for held notes did not catch
        talking = {u.speaker for u in lines}
        script.speakers = {k: s for k, s in script.speakers.items() if s.known or k in talking}
        for s in script.speakers.values():
            if not s.known:             # the samples were made of the wrong lines
                s.voice_ref, s.voice_ref_seconds = None, 0.0
        self._build_voice_refs(script, Path(self.state["stems"]["dialogue"]))

    def _line_request(self, script: Script, u: Utterance) -> engines.LineRequest:
        name = script.speakers[u.speaker].name if u.speaker in script.speakers else u.speaker
        return engines.LineRequest(id=u.id, speaker=name, source=u.text,
                                   seconds=round(self._room(script, u), 2), hint=u.hint)

    def _room(self, script: Script, u: Utterance) -> float:
        """Seconds a line may take: the original's, and a little of the silence after it."""
        return u.duration + min(script.gap_after(u) * 0.8, 0.5)

    def _wps(self, script: Script, u: Utterance) -> float:
        spk = script.speakers.get(u.speaker)
        if spk and spk.words_per_second:
            return spk.words_per_second
        lang = script.target_lang or self.options.target_lang
        return LANGUAGES[lang].words_per_second if lang in LANGUAGES else 2.8

    def predict_seconds(self, script: Script, u: Utterance, text: str) -> float:
        return LEAD + _count_words(text) / self._wps(script, u)

    def _pick_candidate(self, script: Script, u: Utterance, cands: list[str]) -> str | None:
        """The first (most natural) candidate predicted to fit, else the shortest."""
        if not cands:
            return None
        # A little over the next line is fine, as when it is recorded: 0.1 s is kept for a wrong guess.
        budget = (self._room(script, u) + SPILL - 0.1) * self.options.max_speedup
        for c in cands:
            if self.predict_seconds(script, u, c) <= budget:
                return c
        return min(cands, key=lambda c: self.predict_seconds(script, u, c))

    # ---- 5. voice ------------------------------------------------------------------------------

    def _stage_voice(self) -> None:
        script = self.script()
        lang = script.target_lang
        eng = self._engine("voice", "voice", lang)
        translator = getattr(self, "_translator", None)
        if translator is None:      # resumed run: the translator is only needed to shorten lines
            try:
                translator = self._engine("translator", "translate")
            except engines.EngineUnavailable:
                if self.state["engines"].get("translator") not in (None, "hints"):
                    raise           # it wrote the lines, so it should shorten them too
                translator = None
        self.progress.emit("voice", 0.01, f"using {eng.name}")
        talking = {u.speaker for u in script.speech()}
        self._sample_new_voices(script)
        self._prepare_speakers(script, eng, talking)
        lines = [u for u in script.speech() if u.translation]
        names = {k: s.name for k, s in script.speakers.items()}
        try:
            script.save(self.script_path)
            if lines and any(not self._rendered(script, u, eng) for u in lines):
                eng.perform(lines)
            for i, u in enumerate(lines):
                self._render_line(script, u, eng, translator)
                if i % 10 == 9:
                    script.save(self.script_path)   # resume point
                self.progress.emit("voice", (i + 1) / max(1, len(lines)),
                                   f"line {i + 1} of {len(lines)}",
                                   line={"id": u.id, "start": u.start, "text": u.translation,
                                         "speaker": names.get(u.speaker, u.speaker),
                                         "path": u.render.path if u.render else None})
            if eng.checked:
                self._redo_unclear(script, lines, eng)
        finally:
            script.save(self.script_path)
            if hasattr(eng, "cleanup"):
                eng.cleanup()

    def _redo_unclear(self, script: Script, lines: list[Utterance], eng) -> None:
        """Voice models slip now and then: a word swallowed or replaced. Listen to every take with
        speech recognition, and record the unclear ones again, twice at most. With a paid voice only
        the worst are recorded again: a word or two is often clear to people and not to a model."""
        listener = engines.TakeListener(self.ctx)
        if listener.check():
            return
        eng.cleanup()       # the two models do not fit on a small card together
        check = todo = [u for u in lines if u.render and u.render.heard is None]
        if not todo:
            return
        score: dict[str, float] = {}
        before: dict[str, tuple] = {}
        for attempt in range(3):
            self.progress.emit("voice", 1.0, f"listening back to {len(check)} lines")
            heard = listener.clarity([(self.dir / u.render.path, u.translation) for u in check],
                                     script.target_lang)
            free_gpu_memory()
            for u, now in zip(check, heard):
                if u.id in before and now <= score[u.id]:       # no better: keep the earlier take
                    u.render, u.take, u.flags, u.translation = before[u.id]
                else:
                    score[u.id] = now
            check = [u for u in check if score[u.id] < 0.9]
            if not check or attempt == 2:
                break
            fine: set[str] = set()
            if hasattr(eng, "recording"):
                # Clear when it was played, but not in their own voice: only that part again.
                known = [u for u in check if eng.recording(u).exists()]
                played = listener.clarity([(eng.recording(u), u.translation) for u in known],
                                          script.target_lang)
                free_gpu_memory()
                fine = {u.id for u, now in zip(known, played) if now > score[u.id] + 0.05}
                worst = sorted((u for u in check if u.id not in fine and score[u.id] < 0.6
                                and len(u.translation.split()) > 1), key=lambda u: score[u.id])
                paid = {u.id for u in worst[:max(3, len(todo) // 20)]}
                check = [u for u in check if u.id in fine or u.id in paid]
            for i, u in enumerate(check):
                before[u.id] = (u.render, u.take, list(u.flags), u.translation)
                self.progress.emit("voice", 1.0, f"again, more clearly: {i + 1} of {len(check)}")
                u.take = attempt + u.take + 1
                if u.id in fine:
                    eng.same_recording(u, before[u.id][1])
                try:
                    self._render_line(script, u, eng, None)
                except engines.Refused:         # it was spoken once: keep that take
                    u.render, u.take, u.flags, u.translation = before[u.id]
                except BaseException:
                    # Paused: nobody has listened to the new takes yet, so back to the earlier ones.
                    # The new ones are kept and come by again.
                    for x in check[:i + 1]:
                        x.render, x.take, x.flags, x.translation = before[x.id]
                    raise
            eng.cleanup()
        for u in todo:
            u.render.heard = round(score[u.id], 3)
            u.flags = [f for f in u.flags if not f.startswith("unclear")]
            if score[u.id] < 0.8:
                u.flags.append("unclear: some words may be hard to understand")

    def rerender_line(self, line_id: str) -> tuple[Utterance, Speaker]:
        """Record one line again after a review edit. Returns the line with its new take and the
        speaker, whose voice may be new; the caller stores them in the script (the review app is the
        only writer of script.json while someone is editing). Call `close_review()` when done."""
        script = self.script()
        u = next((x for x in script.utterances if x.id == line_id), None)
        if u is None or not u.translation:
            raise ValueError(f"line {line_id} has no translation to record")
        if self._review_voice is None:
            self._review_voice = self._engine("voice", "voice", script.target_lang)
        self._sample_new_voices(script)
        self._prepare_speakers(script, self._review_voice, {u.speaker})
        u.locked = True             # the person chose these words: never replace them
        u.flags = []
        self._render_line(script, u, self._review_voice, None)
        return u, script.speaker(u.speaker)

    def _sample_new_voices(self, script: Script) -> None:
        """Someone who came in with a correction has no sample of their voice yet."""
        talking = {u.speaker for u in script.speech()}
        if any(s.voice_ref is None and s.id in talking for s in script.speakers.values()):
            self._build_voice_refs(script, Path(self.state["stems"]["dialogue"]))

    def _prepare_speakers(self, script: Script, eng, talking: set[str]) -> None:
        for spk in script.speakers.values():
            if spk.voice_ref and (spk.id in talking or eng.casts):
                eng.prepare_speaker(spk, self.dir / spk.voice_ref)

    def change(self, lines: list[dict], speakers: list[dict] | None = None) -> list[str]:
        """Correct the script from outside: words, speakers, what is sung. Lines that were recorded
        already are recorded again, and the film is ready to be mixed again. Returns their ids."""
        with self.lock:
            script = self.script()
            touched = apply_changes(script, lines, speakers or [], self.options.start or 0.0)
            self._sample_new_voices(script)
            script.save(self.script_path)
            if not touched or not self._done("voice"):
                return [u.id for u in touched]      # the voice step still has to come by
            self.reset_from("mix")
            todo = [u for u in touched if u.dubbed]
            if todo:
                eng = self._engine("voice", "voice", script.target_lang)
                try:
                    self._prepare_speakers(script, eng, {u.speaker for u in todo})
                    for i, u in enumerate(todo):
                        self.progress.emit("voice", i / len(todo), f"line {i + 1} of {len(todo)}")
                        try:
                            self._render_line(script, u, eng, None)
                        finally:
                            script.save(self.script_path)
                except BaseException:
                    self.reset_from("voice")        # so that a next run records what is missing
                    raise
                finally:
                    if hasattr(eng, "cleanup"):
                        eng.cleanup()
            return [u.id for u in touched]

    def close_review(self) -> None:
        if self._review_voice is not None and hasattr(self._review_voice, "cleanup"):
            self._review_voice.cleanup()
        self._review_voice = None

    def _orig_slice(self, u: Utterance) -> Path:
        p = self.dir / "lines" / "orig" / f"{_safe(u.id)}.wav"
        if not p.exists():
            a = media.load_audio(self.state["stems"]["dialogue"], channels=1,
                                 start=u.start, end=u.end)
            media.save_audio(p, a)
        return p

    def _render_key(self, script: Script, u: Utterance, text: str, eng) -> str:
        spk = script.speakers.get(u.speaker)
        h = hashlib.sha1()
        for part in (text, u.speaker, spk.voice_ref if spk else "", eng.cache_tag(),
                     f"{u.start:.3f}-{u.end:.3f}", self.options.target_lang):
            h.update(str(part).encode() + b"\0")
        if u.delivery:
            h.update(f"delivery {u.delivery}".encode())
        if u.emotion != "original" or u.take:       # only set in review; keeps older keys valid
            h.update(f"{u.emotion}|{u.take}".encode())
        return h.hexdigest()[:16]

    def _rendered(self, script: Script, u: Utterance, eng) -> bool:
        return bool(u.render) and (self.dir / u.render.path).exists() and \
            u.render.key == self._render_key(script, u, u.translation or "", eng)

    def _tones(self, rendered: list[Utterance], dialogue: np.ndarray) -> dict[str, np.ndarray]:
        """Per speaker, the filter that makes the takes sound recorded like the film."""
        out = {}
        for spk in {u.speaker for u in rendered}:
            orig, takes, seconds = [], [], 0.0
            for u in rendered:
                if u.speaker == spk and seconds < 60:
                    orig.append(dialogue[int(u.start * SR):int(u.end * SR)].mean(axis=1))
                    takes.append(media.load_audio(self.dir / u.render.path, channels=1)[:, 0])
                    seconds += u.duration
            if seconds >= 1.0:          # less says more about the words than about the voice
                out[spk] = dsp.tone_match(np.concatenate(orig), np.concatenate(takes), SR)
        return out

    def _echoes(self, rendered: list[Utterance]) -> list[float | None]:
        """Per line, how much room echo (dB) it needs to sound like the original scene. One line says
        too little about a room, so its neighbours count too, and in a noisy scene the whole film."""
        if self.options.echo == "none" or not rendered:
            return [None] * len(rendered)
        sr = 16_000
        dialogue = media.load_audio(self.state["stems"]["dialogue"], channels=1, sr=sr)[:, 0]
        ir, heard = dsp.room(sr, level_db=0.0)[:, 0], []
        for u in rendered:
            line = dialogue[int(u.start * sr):int(u.end * sr)]
            if not dsp.is_clean(line, sr):
                continue
            take = media.load_audio(self.dir / u.render.path, channels=1, sr=sr)[:, 0]
            wet = dsp.convolve(take, ir)[: len(take)]
            heard.append((u.start, dsp.falls(line, sr), [
                dsp.falls(take + wet * 10 ** (db / 20), sr) for db in dsp.ECHO_LEVELS]))

        def level(lines: list) -> float | None:
            return dsp.echo_level(np.concatenate([x[1] for x in lines]),
                                  [np.concatenate(t) for t in zip(*(x[2] for x in lines))])

        if len(heard) < 4:          # too little to go by: a dry voice stands out less than an echo
            return [None] * len(rendered)
        usual = level(heard)
        out = []
        for u in rendered:
            near = next((n for n in ([x for x in heard if abs(x[0] - u.start) < reach]
                                     for reach in (20, 60)) if len(n) >= 4), None)
            db = level(near) if near else usual
            out.append(db if db is None or self.options.echo == "match" else db - 6)
        return out

    def _render_line(self, script: Script, u: Utterance, eng, translator) -> None:
        spk = script.speaker(u.speaker)
        attempts = 0
        text = u.translation or ""
        while True:
            key = self._render_key(script, u, text, eng)
            if u.render and u.render.key == key and (self.dir / u.render.path).exists():
                return
            raw_path = self.dir / "lines" / "raw" / f"{_safe(u.id)}-{key}.wav"
            if not raw_path.exists():
                raw_path.parent.mkdir(parents=True, exist_ok=True)
                # Write aside, then rename: a paused run must not leave half a take behind.
                part = raw_path.with_name(raw_path.stem + ".part.wav")
                eng.synthesize(text, spk, u, self._orig_slice(u), part)
                replace(part, raw_path)
            raw = dsp.trim_silence(media.load_audio(raw_path, channels=1), SR)
            raw_dur = len(raw) / SR
            # Learn this voice's real speaking rate, to predict lengths better for later lines.
            words = _count_words(text)
            if raw_dur > 0.5 and words:
                rate = words / (raw_dur - LEAD)
                spk.words_per_second = (rate if spk.words_per_second is None
                                        else 0.8 * spk.words_per_second + 0.2 * rate)
            slot = u.duration
            room = self._room(script, u)
            spill = room - slot
            tempo = raw_dur / room if room > 0 else 1.0
            if tempo <= 1.0:
                tempo = self.options.max_slowdown if raw_dur < slot * 0.75 else 1.0
                break
            if tempo <= self.options.max_speedup:
                break
            if raw_dur / self.options.max_speedup - room < SPILL:
                tempo = self.options.max_speedup    # better a little over than cut to a stump
                break
            # Too long: ask for a shorter line, then fall back to a faster read.
            shorter: list[str] = []
            if translator is not None and attempts < self.options.max_retranslate \
                    and not u.locked:
                try:
                    shorter = translator.shorten(script, self._line_request(script, u), text,
                                                 tempo)
                except engines.OutOfCredits:
                    raise
                except Exception as e:
                    self._warn("voice", f"line {u.id}: could not shorten ({e})")
            now = self.predict_seconds(script, u, text)
            options = [] if u.locked else [
                c for c in shorter + u.candidates
                if self.predict_seconds(script, u, c) < now * 0.97]
            if attempts < self.options.max_retranslate and options:
                attempts += 1
                # The fullest version that fits, going by how long this voice took just now.
                fits = room * self.options.max_speedup * now / raw_dur
                text = max((c for c in options if self.predict_seconds(script, u, c) <= fits),
                           key=lambda c: self.predict_seconds(script, u, c),
                           default=min(options, key=lambda c: self.predict_seconds(script, u, c)))
                u.translation = text
                if text not in u.candidates:
                    u.candidates.append(text)
                continue
            tempo = min(tempo, 1.3)
            if not any(f.startswith("rushed") for f in u.flags):
                u.flags.append("rushed: spoken faster than natural to fit")
            break
        fitted_path = self.dir / "lines" / f"{_safe(u.id)}-{key}.wav"
        trimmed = self.dir / "lines" / "raw" / f"{_safe(u.id)}-{key}.trim.wav"
        media.save_audio(trimmed, raw)
        aside = fitted_path.with_name(fitted_path.stem + ".part.wav")
        media.time_stretch(trimmed, aside, tempo)
        replace(aside, fitted_path)
        trimmed.unlink(missing_ok=True)
        dur = media.duration_of(fitted_path)
        u.flags = [f for f in u.flags if not f.startswith("overrun")]
        if dur > u.duration + spill + 0.15:
            u.flags.append(f"overrun: {dur - u.duration:.1f}s past the original line")
        u.render = Render(path=str(fitted_path.relative_to(self.dir)), key=key,
                          raw_duration=round(raw_dur, 3), duration=round(dur, 3),
                          stretch=round(tempo, 3), engine=eng.name)

    # ---- 6. mix --------------------------------------------------------------------------------

    def _stage_mix(self) -> None:
        script = self.script()
        dialogue = media.load_audio(self.state["stems"]["dialogue"], channels=2)
        background = media.load_audio(self.state["stems"]["background"], channels=2)
        n = max(len(dialogue), len(background))
        dialogue = _pad(dialogue, n)
        background = _pad(background, n)
        dub = np.zeros((n, 2), np.float32)
        keep = np.ones(n, np.float32)       # 1 = keep original dialogue, 0 = replaced
        ramp = int(0.03 * SR)
        rendered = [u for u in script.speech() if u.translation and u.render]
        tones, echo = self._tones(rendered, dialogue), dsp.room(SR, level_db=0.0)
        echoes = self._echoes(rendered)
        for i, u in enumerate(rendered):
            line = media.load_audio(self.dir / u.render.path, channels=1)[:, 0]
            if u.speaker in tones:
                tone = tones[u.speaker]
                line = dsp.convolve(line, tone)[len(tone) // 2:][:len(line)].astype(np.float32)
            a = int(u.start * SR)
            b = min(n, a + len(line))
            if b <= a:
                continue
            orig = dialogue[a:min(n, int(u.end * SR))]
            # Level: match the original line's speech level. Pan: keep its stereo position.
            gain_db = dsp.active_rms_db(orig, SR) - dsp.active_rms_db(line, SR)
            gain = 10 ** (np.clip(gain_db, -30, 30) / 20)
            l_db, r_db = dsp.rms_db(orig[:, 0]), dsp.rms_db(orig[:, 1])
            pan = np.clip((r_db - l_db) / 12, -1, 1)
            lr = np.array([np.sqrt((1 - pan) / 2), np.sqrt((1 + pan) / 2)], np.float32) * \
                np.sqrt(2)
            seg = dsp.fade(line[: b - a] * gain, SR)
            placed = seg[:, None] * lr[None, :]
            dub[a:b] += placed
            if echoes[i] is not None:
                # From where the voice is, and only as wide as the original: film dialogue mostly
                # comes from the middle, and an echo all around it sounds like another place.
                mid = dsp.convolve(seg, echo.sum(axis=1) / np.sqrt(2))
                side = dsp.convolve(seg, (echo[:, 0] - echo[:, 1]) / np.sqrt(2))
                width = 10 ** (min(0.0, dsp.rms_db(orig[:, 0] - orig[:, 1])
                                   - dsp.rms_db(orig[:, 0] + orig[:, 1])) / 20)
                tail = mid[:, None] * lr + (side * width)[:, None] * np.array([1, -1], np.float32)
                dub[a:a + len(tail)] += (tail * 10 ** (echoes[i] / 20))[: n - a].astype(np.float32)
            # Mute the original voice under the line (and under any spill past its end).
            m0 = max(0, int((u.start - 0.05) * SR))
            m1 = min(n, max(b, int(u.end * SR)) + int(0.08 * SR))
            keep[m0:m1] = 0.0
            if i % 50 == 0:
                self.progress.emit("mix", 0.5 * i / max(1, len(rendered)), "placing lines")
        keep = _smooth_mask(keep, ramp)
        mix = background + dialogue * keep[:, None] + dub
        out_dir = self.dir / "out"
        tmp = media.save_audio(out_dir / "mix_raw.wav", mix)
        media.save_audio(out_dir / "dub_dialogue.flac", dub)
        media.save_audio(out_dir / "original_dialogue.flac", dialogue)
        self.progress.emit("mix", 0.6, "setting loudness")
        preset = LOUDNESS_PRESETS[self.options.loudness]
        if preset is None:
            ref = media.measure_loudness(self.dir / "audio" / "original.wav")
            target_i, target_tp = ref["i"], -1.0
        else:
            target_i, target_tp = preset
        final = out_dir / "dub_mix.wav"
        media.normalize_loudness(tmp, final, target_i=target_i, target_tp=target_tp)
        tmp.unlink(missing_ok=True)

        # Translated subtitles (the dub script) as a by-product.
        cues, video, where = _dub_cues(script), self.source, self.options
        if self.options.after:
            self.progress.emit("mix", 0.7, "joining the parts")
            final, cues, video, where = self._join(final, cues)
        # Nobody speaks: no subtitles, as ffmpeg refuses an empty file.
        srt = write_srt(cues, out_dir / f"dub.{script.target_lang}.srt") if cues else None

        self.progress.emit("mix", 0.75, "writing the file")
        lang = LANGUAGES[script.target_lang]
        out = Path(self.options.output) if self.options.output else \
            self._free_path(output_path(self.input, where,
                                        media.probe(self.input).duration), "output")
        info = media.probe(video)
        # Write aside, then rename: a pause or a full disk never leaves a broken film behind.
        part = out.with_name(f"{out.stem}.part{out.suffix}")
        try:
            media.mux(video=video, dub_audio=final, out=part, info=info, lang_iso3=lang.iso3,
                      lang_name=lang.native, srt=srt,
                      keep_original_audio=self.options.keep_original_audio)
            replace(part, out)
        finally:
            part.unlink(missing_ok=True)
            if self.options.after:
                final.unlink(missing_ok=True)
                if video != self.input:
                    video.unlink(missing_ok=True)
        self.state["output"] = str(out)
        if srt:
            sidecar = self._free_path(out.with_suffix(".srt"), "sidecar")
            sidecar.write_bytes(srt.read_bytes())
            self.state["sidecar"] = str(sidecar)
        if self.options.write_benchmark_manifest:
            self._write_bench_manifest(script)

    def _join(self, mix: Path, cues: list[Cue]) -> tuple[Path, list[Cue], Path, Options]:
        """All parts up to this one as one: the sound, the subtitles, the picture to go with them,
        and which stretch of the film that is."""
        before = parts.chain(self.options.after)
        starts = [parts.start_of(parts.state_of(p)) for p in before] + [self.options.start or 0.0]
        lengths = [b - a for a, b in zip(starts, starts[1:])]
        sound = parts.join_audio([*((p / "out" / "dub_mix.wav", n)
                                    for p, n in zip(before, lengths)), (mix, None)],
                                 self.dir / "out" / "joined.wav")
        together: list[Cue] = []
        for p, start, n in zip(before, starts, lengths):
            together += [Cue(start + c.start, start + min(c.end, n), c.text)
                         for c in _dub_cues(Script.load(p / "script.json")) if c.start < n]
        together += [Cue(starts[-1] + c.start, starts[-1] + c.end, c.text) for c in cues]
        film = media.probe(self.input).duration
        end = starts[-1] + self.state["media"]["duration"]
        if starts[0] == 0 and end > film - 1:       # the whole film: its picture stays untouched
            return sound, together, self.input, with_changes(self.options, start=None, length=None)
        video = media.cut(self.input, self.dir / "joined.tmp.mkv", starts[0], end - starts[0])
        return (sound, [Cue(c.start - starts[0], c.end - starts[0], c.text) for c in together], video,
                with_changes(self.options, start=starts[0], length=end - starts[0]))

    def _free_path(self, path: Path, key: str) -> Path:
        """`path`, or a numbered variant when a file we did not write is already there. "Movie.nl.srt"
        is often the person's own subtitle (and our translation hint), so it must survive."""
        lang = path.suffixes[-2] if len(path.suffixes) > 1 else ""
        base = path.name[: -len(lang + path.suffix)]
        n, cand = 1, path
        while cand.exists() and str(cand) != self.state.get(key):
            n += 1
            cand = path.with_name(f"{base}.{n}{lang}{path.suffix}")
        return cand

    def _write_bench_manifest(self, script: Script) -> None:
        """A revoice-bench clip manifest (benchmark/README.md), so the dub can be scored with
        `revoice-bench run <job>/bench/manifest.yaml`. JSON is valid YAML."""
        bench = self.dir / "bench"
        bench.mkdir(exist_ok=True)
        rel = lambda p: os.path.relpath(p, bench)  # noqa: E731
        manifest = {
            "id": self.dir.name,
            "source_lang": script.source_lang,
            "target_lang": script.target_lang,
            "video": rel(self.source),
            "original_audio": rel(self.dir / "audio" / "original.wav"),
            "original_dialogue": rel(self.dir / "out" / "original_dialogue.flac"),
            "segments": [
                {"id": u.id, "speaker": u.speaker, "start": u.start, "end": u.end,
                 "source_text": u.text, "hint": u.hint, "target_text": u.translation}
                for u in script.speech() if u.translation and u.render
            ],
            "dubs": [{
                "name": "revoice-" + "-".join(f"{v}" for k, v in sorted(self.state["engines"]
                                                                        .items())
                                              if k in ("voice", "translator")),
                "audio": rel(self.dir / "out" / "dub_mix.wav"),
                "dialogue": rel(self.dir / "out" / "dub_dialogue.flac"),
            }],
        }
        (bench / "manifest.yaml").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


# ---- helpers -----------------------------------------------------------------------------------


LINE_CHANGES = {"id", "text", "speaker", "kind", "emotion", "delivery", "again"}
NEW_LINE = {"start", "end", "text", "speaker", "original", "delivery"}


def _new_lines(script: Script, lines: list[dict], offset: float) -> list[Utterance]:
    """Lines that the transcription missed: those with a `start` instead of an `id`, in the time of
    the film, where this part begins at `offset`."""
    out, taken = [], {u.id for u in script.utterances}
    for c in lines:
        if "id" in c or "start" not in c:
            continue
        what = f"new line at {c['start']}"
        if set(c) - NEW_LINE:
            raise ValueError(f"{what}: unknown {sorted(set(c) - NEW_LINE)}; use {sorted(NEW_LINE)}")
        if not all(c.get(k) for k in ("end", "text", "speaker")):
            raise ValueError(f"{what}: needs end, text and speaker")
        a, b = float(c["start"]) - offset, float(c["end"]) - offset
        if not 0 <= a < b <= script.duration + 0.5:
            raise ValueError(f"{what}: start and end are seconds in this dub's part of the film")
        n = 1
        while f"new{n}" in taken:
            n += 1
        taken.add(f"new{n}")
        out.append(Utterance(f"new{n}", round(a, 3), round(b, 3), "", c.get("original", "")))
    return out


def apply_changes(script: Script, lines: list[dict], speakers: list[dict],
                  offset: float = 0.0) -> list[Utterance]:
    """Put corrections in the script; all of them or, when one is wrong, none. Returns the lines
    that changed. See `revoice change` in the README for what they look like."""
    added = _new_lines(script, lines, offset)
    fresh = iter(added)
    lines = [c if "id" in c or "start" not in c else
             {"id": next(fresh).id, **{k: v for k, v in c.items() if k in LINE_CHANGES}} for c in lines]
    by_id = {u.id: u for u in [*script.utterances, *added]}
    names = {s.name.casefold(): s.id for s in script.speakers.values()}
    for s in speakers:
        if s.get("id") not in script.speakers:
            raise ValueError(f"there is no speaker {s.get('id')!r}")
        if set(s) - {"id", "name", "kind"}:
            raise ValueError(f"a speaker has id, name and kind, not {sorted(set(s))}")
        if s.get("kind", "") not in ("", "man", "woman", "boy", "girl"):
            raise ValueError("a speaker's kind is man, woman, boy or girl")
        if "name" in s:
            names[s["name"].strip().casefold()] = s["id"]
    for c in lines:
        if str(c.get("id")) not in by_id:
            raise ValueError(f"there is no line {c.get('id')!r}")
        if set(c) - LINE_CHANGES:
            raise ValueError(f"line {c['id']}: unknown {sorted(set(c) - LINE_CHANGES)}; "
                             f"use {sorted(LINE_CHANGES)}")
        if c.get("kind", "speech") not in ("speech", "song", "nonverbal"):
            raise ValueError(f"line {c['id']}: kind is speech, song or nonverbal")
        if c.get("emotion", "original") not in ("original", "calmer", "stronger"):
            raise ValueError(f"line {c['id']}: emotion is original, calmer or stronger")
        if "text" in c and not re.search(r"\w", c["text"]):
            raise ValueError(f"line {c['id']}: no words; to keep the original voice, use kind song")
    for s in speakers:
        spk = script.speakers[s["id"]]
        spk.name, spk.kind = s.get("name", spk.name).strip(), s.get("kind", spk.kind)
    touched = []
    for c in lines:
        u = by_id[str(c["id"])]
        if "text" in c:
            u.translation, u.locked = re.sub(r"\s+", " ", c["text"]).strip(), True
        if "speaker" in c:
            who = str(c["speaker"]).strip()
            spk_id = who if who in script.speakers else names.get(who.casefold())
            if spk_id is None:                  # someone new
                n = 0
                while f"speaker_{n}" in script.speakers:
                    n += 1
                spk_id = f"speaker_{n}"
                script.speaker(spk_id).name = who
                names[who.casefold()] = spk_id
            u.speaker = spk_id
        u.kind = c.get("kind", u.kind)
        u.emotion, u.delivery = c.get("emotion", u.emotion), c.get("delivery", u.delivery)
        if c.get("again"):
            u.take += 1
        u.flags = []
        touched.append(u)
    if added:
        script.utterances = sorted([*script.utterances, *added], key=lambda u: u.start)
    return touched


def _cut_line(u: Utterance, pieces: list[dict]) -> list[tuple[Utterance, str]]:
    """A line two people share, cut where the word timings say. Empty when the words differ."""
    counts = [len(p["text"].split()) for p in pieces]
    if len(pieces) < 2 or not all(counts) or sum(counts) != len(u.words) or \
            " ".join(p["text"] for p in pieces).split() != u.text.split():
        return []
    out, at = [], 0
    for i, (p, n) in enumerate(zip(pieces, counts)):
        words = u.words[at:at + n]
        at += n
        start = u.start if i == 0 else max(words[0].start, out[-1][0].end)
        end = max(u.end if i == len(pieces) - 1 else words[-1].end, start + 0.05)
        out.append((with_changes(u, id=f"{u.id}{chr(97 + i)}" if i else u.id, start=round(start, 3),
                                 end=round(end, 3), text=p["text"], words=words, candidates=[],
                                 flags=[]), p["who"].strip()))
    return out


def _dub_cues(script: Script) -> list[Cue]:
    return [Cue(u.start, max(u.end, u.start + (u.render.duration if u.render else 0)), u.translation)
            for u in script.speech() if u.translation]


def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


LEAD = 0.2      # seconds a take needs on top of its words
SPILL = 0.4             # seconds a line may run on into the next one: people talk over each other


def _count_words(text: str) -> float:
    """Words, with a long word counting for more than a short one."""
    words = re.findall(r"\w+", text)
    return (len(words) + sum(map(len, words)) / 4.4) / 2


def _pad(x: np.ndarray, n: int) -> np.ndarray:
    if len(x) >= n:
        return x[:n]
    return np.concatenate([x, np.zeros((n - len(x), x.shape[1]), x.dtype)])


def _smooth_mask(mask: np.ndarray, ramp: int) -> np.ndarray:
    """Turn hard 0/1 edges into short linear ramps, so muting the original voice never clicks."""
    if ramp <= 1:
        return mask
    kernel = np.ones(ramp, np.float32) / ramp
    return np.clip(np.convolve(mask, kernel, mode="same"), 0, 1).astype(np.float32)


def _pick_source_sub(subs: dict[str, Path], options: Options) -> Path | None:
    others = [lang for lang in subs if lang != options.target_lang]
    return subs[others[0]] if others else None


def _line_span(seg: engines.Segment, duration: float) -> tuple[float, float]:
    """When a line is said. Speech recognition now and then times a word backwards or gives it no
    length at all; a line always lasts a moment, inside the film."""
    start = min([seg.start, *(w[1] for w in seg.words)])
    end = max([seg.end, *(w[2] for w in seg.words)])
    shortest = 0.2
    start = min(max(0.0, start), max(0.0, duration - shortest))
    return start, max(start + shortest, min(end, duration))


def _split_by_speaker(segments: list[engines.Segment],
                      turns: list[tuple[float, float, str]]) -> list[engines.Segment]:
    """Give every segment a speaker from diarization turns; split segments whose words change
    speaker part way (two people in one ASR segment)."""
    if not turns:
        return segments

    def who(a: float, b: float) -> str | None:
        best, best_ov = None, 0.0
        for s, e, spk in turns:
            ov = min(b, e) - max(a, s)
            if ov > best_ov:
                best, best_ov = spk, ov
        if best is None:      # in a gap between turns: nearest turn
            mid = (a + b) / 2
            best = min(turns, key=lambda t: min(abs(t[0] - mid), abs(t[1] - mid)))[2]
        return best

    out: list[engines.Segment] = []
    for seg in segments:
        if seg.speaker:
            out.append(seg)
            continue
        if not seg.words:
            seg.speaker = who(seg.start, seg.end)
            out.append(seg)
            continue
        cur: list[tuple[str, float, float]] = []
        cur_spk = None
        for w in seg.words:
            spk = who(w[1], w[2])
            if cur and spk != cur_spk:
                out.append(engines.Segment(cur[0][1], cur[-1][2],
                                           " ".join(x[0] for x in cur), cur, cur_spk))
                cur = []
            cur.append(w)
            cur_spk = spk
        if cur:
            out.append(engines.Segment(cur[0][1], cur[-1][2], " ".join(x[0] for x in cur),
                                       cur, cur_spk))
    return out


def dub(input_path: str | os.PathLike, target_lang: str = "nl", options: Options | None = None,
        on_event: Listener | None = None, **overrides) -> Job:
    """Create a dub job. `dub("Home Alone.mkv", "nl").run()` writes "Home Alone.nl.mkv".

    Keyword overrides set Options fields, e.g. `dub(f, "nl", quality="premium")`.
    """
    opts = options or Options()
    opts.target_lang = target_lang
    for k, v in overrides.items():
        if not hasattr(opts, k):
            raise TypeError(f"unknown option {k!r}")
        setattr(opts, k, v)
    return Job(input_path, opts, [on_event] if on_event else None)


__all__ = ["Job", "Result", "dub", "Event", "Options"]
