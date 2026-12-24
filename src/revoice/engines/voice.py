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


class ChatterboxVoice(VoiceEngine):
    """Chatterbox Multilingual (MIT, 23 languages including Dutch), on this computer.

    Zero-shot cloning from a reference clip. For lines of 3 s or more the original line itself is the
    reference, which carries its emotion over; short lines use the speaker's reference set. Runs in
    its own Python environment (see workers/chatterbox_worker.py). Output carries Resemble's
    inaudible watermark."""

    name = "chatterbox"
    tier = "standard"
    description = "Chatterbox Multilingual on this computer (GPU recommended)"
    languages = {"ar", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "it", "ja", "ko",
                 "ms", "nl", "no", "pl", "pt", "ru", "sv", "sw", "tr", "zh"}

    @classmethod
    def check(cls, ctx=None):
        return None if chatterbox_python() else "run `revoice setup chatterbox`"

    def __init__(self, ctx):
        super().__init__(ctx)
        self._proc = None

    def _worker(self):
        import json
        import subprocess
        if self._proc is None or self._proc.poll() is not None:
            from ..workers import chatterbox_worker
            device = self.ctx.device if self.ctx.device in ("cuda", "mps") else "cpu"
            self.ctx.progress.emit("voice", 0.0, "loading Chatterbox (first time downloads ~3 GB)")
            self._proc = subprocess.Popen(
                [chatterbox_python(), chatterbox_worker.__file__, device],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            ready = self._proc.stdout.readline()
            if not ready or not json.loads(ready).get("ok"):
                raise RuntimeError("Chatterbox worker failed to start; run "
                                   "`revoice setup chatterbox` again")
        return self._proc

    def synthesize(self, text, speaker, utterance, emotion_ref, out):
        import json
        ref = self.ctx.job_dir / speaker.voice_ref if speaker.voice_ref else None
        prompt = emotion_ref if (emotion_ref and utterance.duration >= 3.0) else ref
        exaggeration = 0.3 + 0.5 * expressiveness(utterance, emotion_ref, ref)
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(out).with_suffix(".cb.wav")
        proc = self._worker()
        proc.stdin.write(json.dumps({
            "text": text, "lang": self.ctx.options.target_lang,
            "prompt": str(prompt) if prompt else None, "exaggeration": round(exaggeration, 3),
            "cfg_weight": 0.5, "out": str(tmp)}) + "\n")
        proc.stdin.flush()
        reply = proc.stdout.readline()
        if not reply:
            raise RuntimeError("Chatterbox worker stopped unexpectedly")
        data = json.loads(reply)
        if not data.get("ok"):
            raise RuntimeError(f"Chatterbox: {data.get('error')}")
        take = media.load_audio(tmp, channels=1)
        if data.get("text_end") is not None:
            take = dsp.cut_after_words(take, media.SR, data["text_end"], text)
        media.save_audio(out, take)
        tmp.unlink(missing_ok=True)
        return Path(out)

    def cleanup(self):
        if self._proc and self._proc.poll() is None:
            self._proc.stdin.close()
            try:
                self._proc.wait(timeout=10)
            except Exception:
                self._proc.kill()
        self._proc = None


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
