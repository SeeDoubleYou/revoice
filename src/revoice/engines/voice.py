"""Stage 4: speak each translated line in the character's cloned voice."""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

from .. import dsp, media
from ..languages import LANGUAGES
from .base import VoiceEngine, env
from .rest import request, request_json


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
        import json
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
        import json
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
        mp3 = request("POST", f"{self.base}/text-to-speech/{voice_id}"
                              "?output_format=mp3_44100_128",
                      headers=self.headers, json_body=body)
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
