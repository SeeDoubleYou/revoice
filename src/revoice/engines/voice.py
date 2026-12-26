"""Stage 4: speak each translated line in the character's cloned voice."""

from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np

from .. import dsp, media
from ..atomic import write_text
from ..languages import LANGUAGES
from .base import OutOfCredits, Refused, VoiceEngine, env
from .rest import HTTPError, refused, request, request_json


def arousal(line: Path | None, reference: Path | None) -> float:
    """How much more intense the original line is than the speaker's average, 0..1.

    Loudness and pitch movement relative to the speaker's reference set. Shouting gives ~1,
    whispering ~0. Used to set expressiveness on engines that take a single knob."""
    if not line or not reference or not line.exists() or not reference.exists():
        return 0.5
    a = media.load_audio(line, channels=1, sr=16_000)[:, 0]
    r = media.load_audio(reference, channels=1, sr=16_000)[:, 0]
    if len(a) < 1600 or len(r) < 1600:
        return 0.5
    db = lambda x: 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)  # noqa: E731
    diff = db(a) - db(r)                     # +6 dB = clearly louder than usual
    return float(np.clip(0.5 + diff / 12.0, 0.0, 1.0))


def expressiveness(utterance, line: Path | None, reference: Path | None) -> float:
    """`arousal`, nudged when a reviewer asked for a calmer or stronger read."""
    shift = {"calmer": -0.35, "stronger": 0.35}.get(utterance.emotion, 0.0)
    return float(np.clip(arousal(line, reference) + shift, 0.0, 1.0))


def chatterbox_python() -> str | None:
    """Python that can run Chatterbox: REVOICE_CHATTERBOX_PYTHON, the venv `revoice setup
    chatterbox` makes, or this Python if chatterbox is installed here."""
    import importlib.util
    import sys

    from ..setup import env_python
    explicit = env("REVOICE_CHATTERBOX_PYTHON")
    if explicit:
        return explicit
    py = env_python("chatterbox")
    if py.exists():
        return str(py)
    try:
        if importlib.util.find_spec("chatterbox") is not None:
            return sys.executable
    except ModuleNotFoundError:
        pass
    return None


class WorkerVoice(VoiceEngine):
    """A voice model on this computer that runs in a Python environment of its own, as its libraries
    clash with ReVoice's. One JSON request per line in, one JSON reply per line out."""

    title: str = ""
    tier = "standard"
    local = True

    def __init__(self, ctx):
        super().__init__(ctx)
        self._proc = None

    def _command(self, device: str) -> tuple[list[str], dict[str, str]]:
        """The worker's command, and what to add to its environment."""
        raise NotImplementedError

    def _worker(self):
        import os
        import subprocess
        if self._proc is None or self._proc.poll() is not None:
            device = self.ctx.device if self.ctx.device in ("cuda", "mps") else "cpu"
            self.ctx.progress.emit("voice", 0.0, f"loading {self.title}")
            command, extra = self._command(device)
            self._proc = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
                encoding="utf-8", env={**os.environ, **extra})
            ready = self._proc.stdout.readline()
            if not ready or not json.loads(ready).get("ok"):
                raise RuntimeError(f"{self.title} failed to start; run "
                                   f"`revoice setup {self.name}` again")
        return self._proc

    def _ask(self, req: dict) -> dict:
        proc = self._worker()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        reply = proc.stdout.readline()
        if not reply:
            raise RuntimeError(f"{self.title} stopped unexpectedly")
        data = json.loads(reply)
        if not data.get("ok"):
            raise RuntimeError(f"{self.title}: {data.get('error')}")
        return data

    def cleanup(self):
        if self._proc and self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._proc = None


# What a character says in the sample VoxCPM2 makes of their voice in the new language. Plain
# speech with a pause in it; nobody hears it in the dub.
SAMPLE_TEXT = {
    "nl": "Eigenlijk wilde ik vroeg vertrekken. Toch bleef ik nog even zitten, want het was zo "
          "gezellig met z’n allen.",
    "en": "I was going to leave early. But then I stayed a little longer, because we were all having "
          "such a good time.",
    "de": "Eigentlich wollte ich früh gehen. Dann bin ich doch noch geblieben, weil es so gemütlich "
          "war.",
    "fr": "Au départ, je voulais partir tôt. Mais je suis resté encore un peu, parce qu’on "
          "était bien ensemble.",
    "es": "En realidad quería irme temprano. Pero me quedé un rato más, porque lo estábamos pasando "
          "muy bien.",
    "it": "In realtà volevo andare via presto. Poi però sono rimasto ancora un po’, perché si "
          "stava così bene insieme.",
    "pt": "Na verdade, eu queria sair cedo. Mas fiquei mais um pouco, porque estava tão bom com "
          "todos juntos.",
    "da": "Egentlig ville jeg gå tidligt. Men jeg blev alligevel lidt længere, fordi vi havde det så "
          "hyggeligt.",
    "sv": "Egentligen ville jag gå tidigt. Men jag stannade ändå en stund till, för vi hade det så "
          "trevligt.",
    "no": "Egentlig ville jeg gå tidlig. Men jeg ble likevel litt til, fordi vi hadde det så "
          "hyggelig.",
    "fi": "Oikeastaan halusin lähteä aikaisin. Jäin kuitenkin vielä hetkeksi, koska meillä oli niin "
          "mukavaa.",
    "pl": "Właściwie chciałem wyjść wcześnie. Ale zostałem jeszcze chwilę, bo było nam razem tak "
          "miło.",
    "ru": "Вообще-то я хотел уйти пораньше. Но остался ещё ненадолго, потому что нам было так хорошо "
          "вместе.",
    "tr": "Aslında erken çıkmak istiyordum. Ama biraz daha kaldım, çünkü hep birlikte çok güzel "
          "vakit geçiriyorduk.",
    "el": "Στην πραγματικότητα ήθελα να φύγω νωρίς. Όμως έμεινα λίγο ακόμα, γιατί περνούσαμε τόσο "
          "ωραία όλοι μαζί.",
    "ja": "本当は早く帰るつもりでした。でも、みんなといるのが楽しくて、もう少し残りました。",
    "ko": "사실은 일찍 떠나려고 했어요. 그런데 다 같이 있는 게 너무 즐거워서 조금 더 있었어요.",
    "zh": "其实我本来想早点走。不过大家在一起很开心，所以我又多坐了一会儿。",
}


class VoxCPMVoice(WorkerVoice):
    """VoxCPM2 (Apache 2.0, 30 languages), on this computer.

    Cloned straight from an English clip, a voice keeps some English in its Dutch. So each character
    first says one sentence in the new language, and every line carries on from that sample, with the
    original clip beside it to hold the likeness."""

    name = "voxcpm"
    title = "VoxCPM2"
    description = "VoxCPM2 on this computer (needs a graphics card with 6 GB)"
    languages = set(SAMPLE_TEXT)
    REFERENCE = 20.0        # seconds of the original voice: more adds memory, not likeness

    @classmethod
    def check(cls, ctx=None):
        from ..setup import voxcpm_ready
        return None if voxcpm_ready() else "run `revoice setup voxcpm`"

    def _command(self, device):
        from ..setup import voxcpm_command
        return voxcpm_command(device)

    def _paths(self, speaker) -> tuple[Path, Path]:
        ref = self.ctx.job_dir / speaker.voice_ref
        lang = self.ctx.options.target_lang
        return ref.with_suffix(".short.wav"), ref.with_suffix(f".{lang}.wav")

    def prepare_speaker(self, speaker, reference):
        short, sample = self._paths(speaker)
        if sample.exists() and sample.stat().st_mtime >= Path(reference).stat().st_mtime:
            return
        media.save_audio(short, media.load_audio(reference, channels=1, start=0,
                                                 end=self.REFERENCE))
        text = SAMPLE_TEXT[self.ctx.options.target_lang]
        part = sample.with_suffix(".part.wav")
        for seed in range(1, 4):
            data = self._ask({"text": text, "reference": str(short), "seed": seed,
                              "out": str(part)})
            if 3 <= data["seconds"] <= 12:      # else it broke off or rambled on
                break
        part.replace(sample)

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        req = {"text": text, "seed": utterance.take + 1, "out": str(out)}
        if speaker.voice_ref:
            short, sample = self._paths(speaker)
            req.update(reference=str(short), prompt=str(sample),
                       prompt_text=SAMPLE_TEXT[self.ctx.options.target_lang])
        self._ask(req)
        return Path(out)


class ChatterboxVoice(WorkerVoice):
    """Chatterbox Multilingual (MIT, 23 languages including Dutch), on this computer.

    Zero-shot cloning from a reference clip. For lines of 3 s or more the original line itself is the
    reference, which carries its emotion over; short lines use the speaker's reference set. Runs in
    its own Python environment (see workers/chatterbox_worker.py). Output carries Resemble's
    inaudible watermark."""

    name = "chatterbox"
    title = "Chatterbox"
    description = "Chatterbox Multilingual on this computer (GPU recommended)"
    languages = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko",
                 "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"}

    @classmethod
    def check(cls, ctx=None):
        return None if chatterbox_python() else "run `revoice setup chatterbox`"

    def _command(self, device):
        from ..workers import chatterbox_worker
        return [chatterbox_python(), chatterbox_worker.__file__, device], {}

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        ref = self.ctx.job_dir / speaker.voice_ref if speaker.voice_ref else None
        prompt = emotion_ref if (emotion_ref and utterance.duration >= 3.0) else ref
        exaggeration = 0.3 + 0.5 * expressiveness(utterance, emotion_ref, ref)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(out).with_suffix(".cb.wav")
        # An English reference passes its accent on; without guidance towards it, much less so.
        data = self._ask({
            "text": text, "lang": self.ctx.options.target_lang,
            "prompt": str(prompt) if prompt else None, "exaggeration": round(exaggeration, 3),
            "cfg_weight": 0.0, "out": str(tmp)})
        take = media.load_audio(tmp, channels=1)
        if data.get("text_end") is not None:
            take = dsp.cut_after_words(take, media.SR, data["text_end"], text)
        media.save_audio(out, take)
        tmp.unlink(missing_ok=True)
        return Path(out)


class ElevenLabsVoice(VoiceEngine):
    """ElevenLabs instant voice cloning + text to speech (paid). Voices are created per run from
    each character's reference set and deleted afterwards."""

    name = "elevenlabs"
    tier = "premium"
    description = "ElevenLabs voice cloning (paid, needs ELEVENLABS_API_KEY)"
    base = "https://api.elevenlabs.io/v1"
    model_id = env("REVOICE_ELEVENLABS_MODEL") or "eleven_v4"
    languages = {"en", "ja", "zh", "de", "hi", "fr", "ko", "pt", "it", "es", "id", "nl", "tr",
                 "fil", "pl", "sv", "bg", "ro", "ar", "cs", "el", "fi", "hr", "ms", "sk", "da",
                 "ta", "uk", "ru", "hu", "no", "vi"}

    @classmethod
    def check(cls, ctx=None):
        return None if env("ELEVENLABS_API_KEY") else "set ELEVENLABS_API_KEY"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._created: dict[str, str] = {}      # speaker id -> voice id, this run only

    @property
    def headers(self):
        return {"xi-api-key": env("ELEVENLABS_API_KEY") or ""}

    def prepare_speaker(self, speaker, reference):
        # Voices are deleted after every run, so an id saved in the script by an earlier (paused) run
        # no longer exists: only trust the ones made here.
        if speaker.id in self._created:
            speaker.engine_voice_ids[self.name] = self._created[speaker.id]
            return
        data = request_json("POST", f"{self.base}/voices/add", headers=self.headers, fields={
            "name": f"revoice {self.ctx.job_dir.name[:24]} {speaker.id}"[:60],
            "description": "Temporary ReVoice dub voice (personal use)",
            "remove_background_noise": False,
        }, files={"files": [reference]})
        speaker.engine_voice_ids[self.name] = data["voice_id"]
        self._created[speaker.id] = data["voice_id"]

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        voice_id = speaker.engine_voice_ids[self.name]
        ref = self.ctx.job_dir / speaker.voice_ref if speaker.voice_ref else None
        a = expressiveness(utterance, emotion_ref, ref)
        # Older models carry the accent of the reference's language along, and read notes aloud.
        directed = self.model_id.startswith(("eleven_v3", "eleven_v4"))
        note = ", ".join(n for n in (utterance.delivery, {"calmer": "calmer", "stronger": "intense"}
                                     .get(utterance.emotion)) if n)
        body = {
            "text": f"[{note}] {text}" if directed and note else text, "model_id": self.model_id,
            "voice_settings": {"stability": round(0.55 - 0.3 * a, 2), "similarity_boost": 0.8,
                               "style": round(0.15 + 0.4 * a, 2), "use_speaker_boost": True},
        }
        if directed:        # no style setting: the note says how to play it
            body["voice_settings"] = {"stability": 0.5, "similarity_boost": 0.75}
        if self.model_id not in ("eleven_multilingual_v2",):
            body["language_code"] = self.ctx.options.target_lang
        try:
            mp3 = request("POST", f"{self.base}/text-to-speech/{voice_id}"
                                  "?output_format=mp3_44100_128",
                          headers=self.headers, json_body=body)
        except HTTPError as e:
            if refused(e.body):
                raise Refused("ElevenLabs", [utterance], self.ctx.options.start or 0.0,
                              kept=False) from None
            raise
        tmp = Path(out).with_suffix(".mp3")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(mp3)
        media.save_audio(out, media.load_audio(tmp, channels=1))
        tmp.unlink(missing_ok=True)
        return Path(out)

    def cleanup(self):
        for vid in self._created.values():
            try:
                request("DELETE", f"{self.base}/voices/{vid}", headers=self.headers, retries=0)
            except Exception:
                pass
        self._created.clear()

    def cache_tag(self):
        return f"{self.name}:{self.model_id}"


class DialogueVoice(WorkerVoice):
    """Whole scenes performed as one conversation by stock ElevenLabs voices (paid), then given the
    characters' own voices on this computer.

    Lines recorded one by one never sound like people talking to each other. Here every line answers
    the one before it, in the melody of a native speaker. Only text is sent out, never a voice."""

    name = "dialogue"
    title = "Voice conversion"
    tier = "premium"
    local = False
    casts = True
    checked = True          # a retake is a few words, not a scene
    description = "ElevenLabs dialogue in stock voices (paid), converted on this computer"
    languages = ElevenLabsVoice.languages
    base = ElevenLabsVoice.base
    model_id = "eleven_v4"
    LETTERS = 1800          # per request; the service is unreliable above 2000
    VOICES = 10             # per request, its limit
    # Tried and good, in this order. Other languages use the most used voices of the library.
    # Written out in full for Dutch, so that a film is cast the same on every computer.
    CAST = {"nl": {
        "child": ["94W4cf0CMSgymY1uoRiX", "OlBRrVAItyi00MuGMbna", "EjNgEkMEjlQoSbUC5NeT",
                  "OtEfb2LVzIE45wdYe54M", "diwmCoikrXSjiTKbIHz9", "mg9npuuaf8WJphS6E0Rt",
                  "2bNrEsM0omyhLiEyOwqY", "7qdUFMklKPaaAVMsBTBt", "XCOm4Hr4NoqIsKeVFU2y",
                  "fhanKiMm3UwoLV7DVYQm"],
        "female": ["D6MRWCKoavI2xUJXmaCb", "OlBRrVAItyi00MuGMbna", "tfweP7lGJyLeNV9dH1Rm",
                   "mNOlrB5V39qx4wQwSjG3", "8B6lPskx1bcErhNkFdqo", "KhYneopLIEaUSIqd0XIG",
                   "3fjjbhBA9yI42Aoj0o18", "T1uvaoKN7LLhSt9tmJUv"],
        "male": ["eQIVHCAcQuAFeJps0K5l", "fzC7H9Y1bPn3gzVLtghe", "AVIlLDn2TVmdaDycgbo3",
                 "jfwdd64Nlhnj6vcFqRHZ", "tvFp0BgJPrEXGoDhDIA4", "49dczJmfGX7RoeudoOPi",
                 "cblS8WYNsiBLGnlV6jjx", "gdTrLNuwWUaxC0z5n1j7", "DYfqtQfWhbc1Z0SLiCWw",
                 "UdwnkJaZxPCOeR3qITvA"]}}
    ANY = {"child": ["cgSgspJ2msm6clMCkdW9"], "female": ["EXAVITQu4vr4xnSDxMaL"],
           "male": ["CwhRBWXzGAHq8TQ4Fs17"]}

    def __init__(self, ctx):
        super().__init__(ctx)
        self._cast: dict[str, str] = {}             # speaker id -> stock voice id
        self._refs: dict[str, Path] = {}            # speaker id -> sample of their own voice
        self._library: dict[str, list[str]] = {}    # kind of voice -> stock voice ids

    @classmethod
    def check(cls, ctx=None):
        if not env("ELEVENLABS_API_KEY"):
            return "set ELEVENLABS_API_KEY"
        return None if chatterbox_python() else "run `revoice setup chatterbox`"

    def _command(self, device):
        from ..workers import convert_worker
        return [chatterbox_python(), convert_worker.__file__, device], {}

    @property
    def headers(self):
        return {"xi-api-key": env("ELEVENLABS_API_KEY") or ""}

    # ---- who plays whom ------------------------------------------------------------------------

    def _voices(self, kind: str) -> list[str]:
        if kind not in self._library:
            lang = self.ctx.options.target_lang
            found = []
            try:
                data = request_json(
                    "GET", f"{self.base}/shared-voices?language={lang}&page_size=100"
                           f"&gender={'male' if kind == 'male' else 'female'}"
                           "&sort=usage_character_count_1y", headers=self.headers)
                usable = [v for v in data.get("voices", [])
                          if v.get("free_users_allowed") and (v.get("rate") or 1) <= 1
                          and v.get("accent") in (None, "", "standard")]
                # Talkers before narrators; for a child the youngest voices.
                usable.sort(key=lambda v: (kind == "child" and v.get("age") != "young",
                                           v.get("use_case") != "conversational"))
                found = [v["voice_id"] for v in usable]
            except OutOfCredits:
                raise
            except Exception:       # the key may not be allowed to look; the known voices still work
                pass
            known = self.CAST.get(lang, {}).get(kind, [])
            self._library[kind] = known + [v for v in found if v not in known] or self.ANY[kind]
        return self._library[kind]

    def prepare_speaker(self, speaker, reference):
        voice = speaker.engine_voice_ids.get(self.name)
        if not voice:
            kind = {"man": "male", "woman": "female", "boy": "child", "girl": "child"}.get(
                speaker.kind) or self._heard(reference)
            voices = self._voices(kind)
            taken = list(self._cast.values())
            voice = min(voices[: self.VOICES], key=taken.count)
            speaker.engine_voice_ids[self.name] = voice
        self._cast[speaker.id] = voice
        self._refs[speaker.id] = Path(reference)

    @staticmethod
    def _heard(reference: Path) -> str:
        """Man, woman or child, by the low end of the voice: people raise it, rarely lower it."""
        f0 = dsp.pitch_track(media.load_audio(reference, channels=1, sr=16_000)[:, 0], 16_000)
        low = float(np.percentile(f0[f0 > 0], 10)) if (f0 > 0).any() else 120.0
        return "male" if low < 170 else "female" if low < 205 else "child"

    # ---- the performance -----------------------------------------------------------------------

    def _said(self, u, text: str) -> str:
        note = ", ".join(n for n in (u.delivery, {"calmer": "calmer", "stronger": "intense"}
                                     .get(u.emotion)) if n)
        return f"[{note}] {text}" if note else text

    def _path(self, u, text: str) -> Path:
        import hashlib
        key = "|".join((self._said(u, text), self._voice_of(u.speaker), str(u.take)))
        return self.ctx.path("lines", "dialogue",
                             re.sub(r"[^A-Za-z0-9_.-]+", "_", u.id) + "-"
                             + hashlib.sha1(key.encode()).hexdigest()[:16] + ".wav")

    def _voice_of(self, speaker_id: str) -> str:
        return self._cast.get(speaker_id) or self._voices("male")[0]

    @property
    def _refusals(self) -> Path:
        return self.ctx.path("lines", "dialogue", "refused.json")

    def _refused(self) -> list[dict[str, str]]:
        """What the service refused before: per request, the words of every line in it."""
        try:
            return json.loads(self._refusals.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def _check_refused(self, lines: list) -> None:
        """Never send refused words twice: one of the lines must have changed first."""
        now = {u.id: self._said(u, u.translation) for u in lines}
        for words in self._refused():
            same = [u for u in lines if now[u.id] == words.get(u.id)]
            if len(same) == len(words) and \
                    any(not self._path(u, u.translation).exists() for u in same):
                raise Refused("ElevenLabs", same,
                              self.ctx.options.start or 0.0)

    def _perform(self, lines: list, only: set | None = None) -> None:
        """Have (line, text) pairs played as one conversation, and keep a file per line."""
        import base64
        try:
            data = request_json(
                "POST", f"{self.base}/text-to-dialogue/with-timestamps?output_format=mp3_44100_128",
                headers=self.headers, json_body={
                    "inputs": [{"text": self._said(u, t), "voice_id": self._voice_of(u.speaker)}
                               for u, t in lines],
                    "model_id": self.model_id, "language_code": self.ctx.options.target_lang,
                    "settings": {"stability": 0.4}, "seed": 7 + max(u.take for u, _ in lines)})
        except HTTPError as e:
            if not refused(e.body):
                raise
            write_text(self._refusals, json.dumps(
                [*self._refused(), {u.id: self._said(u, t) for u, t in lines}], ensure_ascii=False))
            raise Refused("ElevenLabs", [u for u, _ in lines],
                          self.ctx.options.start or 0.0) from None
        tmp = self.ctx.path("lines", "dialogue", "performance.mp3")
        tmp.write_bytes(base64.b64decode(data["audio_base64"]))
        audio = media.load_audio(tmp, channels=1)
        cuts = self._cuts(tmp, audio, [t for _, t in lines])
        tmp.unlink(missing_ok=True)
        spans: dict[int, tuple[float, float]] = {}
        for s in data["voice_segments"]:
            i, a, b = s["dialogue_input_index"], s["start_time_seconds"], s["end_time_seconds"]
            a0, b0 = spans.get(i, (a, b))
            spans[i] = (min(a, a0), max(b, b0))
        # The service's times are up to a word off: cut in the pause between two lines.
        order = sorted(spans)
        for i, k in zip(order, order[1:]):
            cut = dsp.quiet_spot(audio[:, 0], media.SR, (spans[i][1] + spans[k][0]) / 2)
            spans[i], spans[k] = (spans[i][0], cut), (cut, spans[k][1])
        if cuts:
            spans = dict(enumerate(zip(cuts, cuts[1:])))
        for i, (a, b) in spans.items():
            u, text = lines[i]
            take = audio[int(a * media.SR):int(b * media.SR)]
            if (only is None or i in only) and len(take) > 0.1 * media.SR:
                media.save_audio(self._path(u, text), dsp.trim_silence(take, media.SR))

    def _cuts(self, recording: Path, audio: np.ndarray, texts: list[str]) -> list[float] | None:
        """Where one line ends and the next begins, by listening. In a long scene the service's
        times drift by up to a second, which gives a line the end of the one before it."""
        from ..pipeline import free_gpu_memory
        from .transcription import TakeListener, words_per_line
        listener = TakeListener(self.ctx)
        if len(texts) < 4 or listener.check():      # a few lines: no time to drift
            return None
        found = words_per_line(listener.words(recording, self.ctx.options.target_lang), texts)
        free_gpu_memory()
        if sum(f is not None for f in found) < 0.6 * len(texts):
            return None                             # hardly understood: the times are a better guess
        return dsp.cuts_between(audio[:, 0], media.SR, found)

    def perform(self, lines: list) -> None:
        """Play all lines of the film, scene by scene. Scenes that were played before are kept."""
        self._check_refused(lines)
        todo, scene, voices = [], [], set()

        def close(at: int) -> None:
            nonlocal scene, voices
            todo.append(scene[:at])
            scene = scene[at:]
            voices = {self._voice_of(x.speaker) for x in scene}

        for u in lines:
            size = sum(len(self._said(x, x.translation)) for x in scene)
            if scene and size + len(self._said(u, u.translation)) > self.LETTERS:
                # Cut at the longest silence in the last half: most likely between two scenes.
                gaps = [scene[i].start - scene[i - 1].end for i in range(1, len(scene))]
                gaps.append(u.start - scene[-1].end)
                half = len(gaps) // 2
                close(half + 1 + max(range(len(gaps) - half), key=lambda i: gaps[half + i]))
            if len(voices | {self._voice_of(u.speaker)}) > self.VOICES:
                close(len(scene))
            scene.append(u)
            voices.add(self._voice_of(u.speaker))
        todo.append(scene)
        for n, part in enumerate(todo):
            self.ctx.progress.emit("voice", 0.02, f"playing scene {n + 1} of {len(todo)}")
            new = [i for i, u in enumerate(part) if not self._path(u, u.translation).exists()]
            if not new:
                continue
            # After a pause most of a scene may be there: play from the first to the last line that
            # is missing. A few loose ones are played later, each between its neighbours.
            if len(new) < len(part) and len(new) <= 3:
                continue
            first = new[0]
            self._perform([(u, u.translation) for u in part[first:new[-1] + 1]],
                          only={i - first for i in new})
        by_speaker: dict[str, list] = {}
        for u in lines:
            if self._path(u, u.translation).exists() and u.speaker in self._refs:
                by_speaker.setdefault(u.speaker, []).append((u, u.translation))
        batches = []
        for own in by_speaker.values():
            seconds = self.JOINED
            for line in own:
                if seconds >= self.JOINED:
                    batches.append([])
                    seconds = 0.0
                batches[-1].append(line)
                seconds += media.duration_of(self._path(*line)) + self.PAUSE
        for n, batch in enumerate(batches):
            self.ctx.progress.emit("voice", 0.02 + 0.3 * n / len(batches),
                                   f"giving them their own voices: {n + 1} of {len(batches)}")
            if any(not self._own(*line).exists() for line in batch):
                self._convert(batch)

    # ---- their own voices ----------------------------------------------------------------------

    JOINED = 15.0           # seconds to convert in one go: a short line alone loses its words
    PAUSE = 0.4

    def _own(self, u, text: str) -> Path:
        played = self._path(u, text)
        return played.with_name(played.stem + ".own.wav")

    def _convert(self, lines: list, only: str | None = None) -> None:
        """Give takes of one speaker their own voice, in one go, and keep a file per line."""
        pause = np.zeros(int(self.PAUSE * media.SR), np.float32)
        parts, at, spans = [pause], len(pause), []
        for u, text in lines:
            x = media.load_audio(self._path(u, text), channels=1)[:, 0]
            spans.append((at, at + len(x)))
            parts += [x, pause]
            at += len(x) + len(pause)
        joined = media.save_audio(self.ctx.path("lines", "dialogue", "joined.wav"),
                                  np.concatenate(parts)[:, None])
        out = joined.with_name("joined.own.wav")
        self._ask({"audio": str(joined), "voice": str(self._refs[lines[0][0].speaker]),
                   "out": str(out)})
        audio = media.load_audio(out, channels=1)
        margin = len(pause) // 4
        for (u, text), (a, b) in zip(lines, spans):
            if only in (None, u.id):
                media.save_audio(self._own(u, text), audio[a - margin:b + margin])
        joined.unlink(missing_ok=True)
        out.unlink(missing_ok=True)

    def recording(self, u) -> Path:
        """The line as it was played, before it got the character's own voice."""
        return self._path(u, u.translation)

    def same_recording(self, u, take: int) -> None:
        """Let a new take start from the recording of an earlier one, which costs nothing."""
        import shutil
        now, u.take = u.take, take
        earlier = self.recording(u)
        u.take = now
        if earlier.exists():
            shutil.copyfile(earlier, self.recording(u))

    def _script_lines(self) -> list:
        from ..script import Script
        saved = self.ctx.job_dir / "script.json"
        return [u for u in Script.load(saved).speech() if u.translation] if saved.exists() else []

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        played = self._path(utterance, text)
        if not played.exists():         # other words now: play it again between its neighbours
            lines = self._script_lines()
            at = next((i for i, u in enumerate(lines) if u.id == utterance.id), None)
            before = [] if not at else [(lines[at - 1], lines[at - 1].translation)]
            after = [] if at is None else [(u, u.translation) for u in lines[at + 1:at + 2]]
            self._perform([*before, (utterance, text), *after], only={len(before)})
        if not played.exists():
            raise RuntimeError(f"ElevenLabs left out line {utterance.id}")
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        if not speaker.voice_ref:
            media.save_audio(out, media.load_audio(played, channels=1))
            return Path(out)
        own = self._own(utterance, text)
        if not own.exists():            # with a few other lines of theirs, for the company
            others = [(u, u.translation) for u in self._script_lines()
                      if u.speaker == utterance.speaker and u.id != utterance.id
                      and self._path(u, u.translation).exists()]
            others.sort(key=lambda x: abs(x[0].start - utterance.start))
            self._refs[utterance.speaker] = self.ctx.job_dir / speaker.voice_ref
            self._convert([*others[:3], (utterance, text)], only=utterance.id)
        media.save_audio(out, media.load_audio(own, channels=1))
        return Path(out)

    def cache_tag(self):
        return f"{self.name}:{self.model_id}:2"


class PlaceholderVoice(VoiceEngine):
    """A buzzing stand-in voice with syllable rhythm, no model. Only for tests and dry runs of the
    pipeline; never chosen automatically."""

    name = "placeholder"
    tier = "fallback"
    description = "test tone with speech rhythm (pipeline tests only)"
    languages = set(LANGUAGES)

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        lang = self.ctx.options.target_lang
        wps = LANGUAGES[lang].words_per_second if lang in LANGUAGES else 2.8
        n_words = max(1, len(re.findall(r"\w+", text)))
        dur = n_words / wps
        sr = 24_000
        t = np.arange(int(dur * sr)) / sr
        f0 = 110 + (zlib.crc32(speaker.id.encode()) % 7) * 18
        voice = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 6))
        syll = 0.5 * (1 - np.cos(2 * np.pi * 4.0 * t))     # ~4 syllables per second
        env_ = np.minimum(1, np.minimum(t, dur - t) / 0.03)
        audio = (0.08 * voice * syll * env_).astype(np.float32)
        return media.save_audio(out, audio, sr=sr)
