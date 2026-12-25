"""Stage 2: who says what, when. ASR with word timings, and speaker diarization."""

from __future__ import annotations

from pathlib import Path

from .. import media
from ..atomic import write_text
from ..subtitles import read_srt, strip_sdh
from .base import Diarizer, Segment, Transcriber, Transcript, env, module_missing
from .rest import request_json


class FasterWhisper(Transcriber):
    """Whisper large-v3 through CTranslate2: about 100 languages, word timestamps, runs on an NVIDIA
    GPU (fast) or CPU (slow)."""

    name = "faster-whisper"
    tier = "standard"
    description = "Whisper large-v3 on this computer (faster-whisper)"
    model_size = env("REVOICE_WHISPER_MODEL") or "large-v3"

    @classmethod
    def check(cls, ctx=None):
        return module_missing("faster_whisper", "local")

    def transcribe(self, dialogue: Path, language: str | None) -> Transcript:
        from faster_whisper import WhisperModel

        device = "cuda" if self.ctx.device == "cuda" else "cpu"
        if device == "cuda":
            import torch  # noqa: F401  (on Windows this loads the CUDA libraries Whisper needs)
        model = WhisperModel(self.model_size, device=device,
                             compute_type="float16" if device == "cuda" else "int8")
        # Decode here: faster-whisper's own reader breaks on newer PyAV versions.
        audio = media.load_audio(dialogue, channels=1, sr=16_000)[:, 0]
        total = len(audio) / 16_000 or 1.0
        segs, info = model.transcribe(
            audio, language=language, word_timestamps=True, vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300}, condition_on_previous_text=False,
            beam_size=5)
        out = []
        for s in segs:
            words = [(w.word.strip(), float(w.start), float(w.end)) for w in (s.words or [])]
            out.append(Segment(float(s.start), float(s.end), s.text.strip(), words))
            self.ctx.progress.emit("transcribe", 0.7 * min(1.0, s.end / total))
        return Transcript(language=info.language, segments=out)


def clearness(heard: str, wanted: str) -> float:
    """How much of `wanted` was heard, 0..1, whatever the capitals, accents and punctuation."""
    import difflib
    import unicodedata

    def plain(s: str) -> str:
        s = unicodedata.normalize("NFKD", s.casefold())
        return "".join(c for c in s if c.isalnum())     # "vis haakjes" is as clear as "vishaakjes"
    return difflib.SequenceMatcher(None, plain(heard), plain(wanted), autojunk=False).ratio()


def words_per_line(words: list[tuple[str, float, float]],
                   lines: list[str]) -> list[tuple[float, float] | None]:
    """When each of `lines` is heard in a recording that holds all of them in order: from its first
    word to its last. None for a line of which nothing was recognised."""
    import difflib
    import unicodedata

    def plain(s: str) -> str:
        s = unicodedata.normalize("NFKD", s.casefold())
        return "".join(c for c in s if c.isalnum())

    wanted = [(plain(w), i) for i, t in enumerate(lines) for w in t.split() if plain(w)]
    heard = [(plain(w), a, b) for w, a, b in words if plain(w)]
    like: dict[tuple[str, str], float] = {}

    def gain(x: str, y: str) -> float:
        if (x, y) not in like:
            like[x, y] = 2 * difflib.SequenceMatcher(None, x, y, autojunk=False).ratio() - 0.9
        return like[x, y]

    # The best way to walk through both in order, where either may skip a word.
    skip = -0.3
    score = [[skip * k for k in range(len(heard) + 1)]]
    for j, (w, _) in enumerate(wanted, 1):
        row, above = [skip * j], score[-1]
        for k, (h, _, _) in enumerate(heard, 1):
            row.append(max(above[k - 1] + gain(w, h), above[k] + skip, row[k - 1] + skip))
        score.append(row)
    found: list[tuple[float, float] | None] = [None] * len(lines)
    j, k = len(wanted), len(heard)
    while j and k:
        w, i = wanted[j - 1]
        h, a, b = heard[k - 1]
        if abs(score[j][k] - score[j - 1][k - 1] - gain(w, h)) < 1e-9:
            if gain(w, h) > 0:
                end = found[i][1] if found[i] else b
                found[i] = (a, end)
            j, k = j - 1, k - 1
        elif abs(score[j][k] - score[j - 1][k] - skip) < 1e-9:
            j -= 1
        else:
            k -= 1
    return found


class TakeListener:
    """Listens to recorded takes with Whisper, to find the ones that went wrong."""

    def __init__(self, ctx):
        self.ctx = ctx

    def check(self) -> str | None:
        """None if it can run here: with a graphics card, and Whisper already on this computer."""
        if self.ctx.device != "cuda":
            return "too slow without a graphics card"
        if FasterWhisper.check():
            return FasterWhisper.check()
        from faster_whisper.utils import download_model
        try:
            download_model(FasterWhisper.model_size, local_files_only=True)
        except Exception:
            return "Whisper is not downloaded"
        return None

    def _model(self):
        """Whisper, and what keeps it from writing "elf" as "11"."""
        import torch  # noqa: F401  (on Windows this loads the CUDA libraries Whisper needs)
        from faster_whisper import WhisperModel
        model = WhisperModel(FasterWhisper.model_size, device="cuda", compute_type="int8_float16")
        digits = [i for t, i in model.hf_tokenizer.get_vocab().items()
                  if any(c.isdigit() for c in t) and not t.startswith("<")]
        return model, [-1, *digits]

    def words(self, recording: Path, lang: str) -> list[tuple[str, float, float]]:
        """Every word of a recording, with when it is said."""
        import numpy as np
        model, suppress = self._model()
        audio = media.load_audio(recording, channels=1, sr=16_000)[:, 0]
        lead = 0.3
        segs, _ = model.transcribe(np.pad(audio, int(lead * 16_000)), language=lang, beam_size=5,
                                   word_timestamps=True, condition_on_previous_text=False,
                                   suppress_tokens=suppress)
        return [(w.word.strip(), w.start - lead, w.end - lead) for s in segs for w in s.words]

    def clarity(self, takes: list[tuple[Path, str]], lang: str) -> list[float]:
        import numpy as np
        model, suppress = self._model()
        out = []
        for path, text in takes:
            audio = media.load_audio(path, channels=1, sr=16_000)[:, 0]
            segs, _ = model.transcribe(np.pad(audio, 4_800), language=lang,
                                       condition_on_previous_text=False,
                                       suppress_tokens=suppress)
            out.append(clearness(" ".join(s.text for s in segs), text))
        return out


class ElevenLabsScribe(Transcriber):
    """ElevenLabs Scribe speech-to-text: word timings and speaker labels in one call."""

    name = "scribe"
    tier = "premium"
    description = "ElevenLabs Scribe (paid, needs ELEVENLABS_API_KEY; includes speakers)"
    model_id = env("REVOICE_SCRIBE_MODEL") or "scribe_v2"
    labels_speakers = True

    @classmethod
    def check(cls, ctx=None):
        return None if env("ELEVENLABS_API_KEY") else "set ELEVENLABS_API_KEY"

    def transcribe(self, dialogue: Path, language: str | None) -> Transcript:
        upload = self.ctx.path("tmp", "scribe.flac")
        media.save_audio(upload, media.load_audio(dialogue, channels=1, sr=24_000), sr=24_000)
        # The answer is kept: a dub that is stopped after it does not pay for it again.
        import hashlib
        import json
        key = hashlib.sha1(f"{self.model_id}|{language}|".encode() + upload.read_bytes()).hexdigest()
        kept = self.ctx.path("tmp", f"scribe-{key[:16]}.json")
        if kept.exists():
            data = json.loads(kept.read_text(encoding="utf-8"))
        else:
            self.ctx.progress.emit("transcribe", 0.1, "uploading to ElevenLabs Scribe")
            data = request_json(
                "POST", "https://api.elevenlabs.io/v1/speech-to-text",
                headers={"xi-api-key": env("ELEVENLABS_API_KEY") or ""},
                fields={"model_id": self.model_id, "language_code": language, "diarize": True,
                        "timestamps_granularity": "word", "tag_audio_events": False},
                files={"file": upload}, timeout=3600)
            write_text(kept, json.dumps(data))
        upload.unlink(missing_ok=True)
        words = [w for w in data.get("words", []) if w.get("type") == "word"]
        segments = _group_words(
            [(w["text"], float(w["start"]), float(w["end"]), w.get("speaker_id")) for w in words])
        lang = data.get("language_code")
        if lang and len(lang) == 3:
            from ..languages import from_container_tag
            l3 = from_container_tag(lang)
            lang = l3.code if l3 else lang
        return Transcript(language=lang, segments=segments, has_speakers=True)


def _group_words(words: list[tuple[str, float, float, str | None]], max_gap: float = 0.6,
                 max_len: float = 12.0) -> list[Segment]:
    """Group word timings into lines: break on speaker change, a pause, or sentence end + pause."""
    out: list[Segment] = []
    cur: list[tuple[str, float, float, str | None]] = []
    for w in words:
        if cur:
            gap = w[1] - cur[-1][2]
            sentence_end = cur[-1][0].rstrip().endswith((".", "?", "!"))
            if (w[3] != cur[-1][3] or gap > max_gap or (sentence_end and gap > 0.25)
                    or w[2] - cur[0][1] > max_len):
                out.append(_seg(cur))
                cur = []
        cur.append(w)
    if cur:
        out.append(_seg(cur))
    return out


def _seg(ws: list[tuple[str, float, float, str | None]]) -> Segment:
    text = " ".join(w[0].strip() for w in ws).replace(" ,", ",").replace(" .", ".")
    return Segment(ws[0][1], ws[-1][2], text, [(w[0], w[1], w[2]) for w in ws], ws[0][3])


class SubtitleTranscriber(Transcriber):
    """Uses source-language subtitles as the transcript, with the cue times as line timings.

    No speech recognition at all, so it runs anywhere, but subtitle timing is looser than speech
    and captions are often condensed. Picked automatically only when no ASR engine is installed."""

    name = "subtitles"
    tier = "fallback"
    description = "source-language subtitles as the transcript (no ASR; loose timing)"

    def __init__(self, ctx, srt: Path | None = None):
        super().__init__(ctx)
        self.srt = srt

    def transcribe(self, dialogue: Path, language: str | None) -> Transcript:
        if self.srt is None:
            raise RuntimeError("no source-language subtitles were found for the subtitles "
                               "transcriber; pass --subs or install an ASR engine")
        segs = []
        for c in read_srt(self.srt):
            text = strip_sdh(c.text)
            if text:
                segs.append(Segment(c.start, c.end, text))
        return Transcript(language=language, segments=segs)


# ---- diarization -------------------------------------------------------------------------------


class PyannoteDiarizer(Diarizer):
    """pyannote community-1 speaker diarization (CC BY 4.0; gated: accept the terms on Hugging Face
    and set HF_TOKEN)."""

    name = "pyannote"
    tier = "standard"
    description = "pyannote community-1 on this computer (needs HF_TOKEN)"
    model_id = env("REVOICE_PYANNOTE_MODEL") or "pyannote/speaker-diarization-community-1"

    @classmethod
    def check(cls, ctx=None):
        miss = module_missing("pyannote.audio", "local")
        if miss:
            return miss
        if not (env("HF_TOKEN") or env("HUGGING_FACE_HUB_TOKEN")):
            return ("set HF_TOKEN after accepting the model terms at "
                    "https://huggingface.co/pyannote/speaker-diarization-community-1")
        return None

    def diarize(self, dialogue: Path) -> list[tuple[float, float, str]]:
        import torch
        from pyannote.audio import Pipeline

        token = env("HF_TOKEN") or env("HUGGING_FACE_HUB_TOKEN")
        pipe = Pipeline.from_pretrained(self.model_id, token=token)
        if self.ctx.device == "cuda":
            pipe.to(torch.device("cuda"))
        audio = media.load_audio(dialogue, channels=1, sr=16_000)
        wav = torch.from_numpy(audio.T.copy())
        result = pipe({"waveform": wav, "sample_rate": 16_000})
        # community-1 returns an object with an "exclusive" (one speaker at a time) annotation,
        # which maps cleanly onto ASR words; older pipelines return the annotation directly.
        ann = result
        for attr in ("exclusive_speaker_diarization", "speaker_diarization"):
            if getattr(result, attr, None) is not None:
                ann = getattr(result, attr)
                break
        return [(float(turn.start), float(turn.end), str(spk))
                for turn, _, spk in ann.itertracks(yield_label=True)]


class SingleSpeaker(Diarizer):
    """Everyone is one speaker. Every line gets the same cloned voice."""

    name = "single"
    tier = "fallback"
    description = "one voice for everyone (no diarization)"

    def diarize(self, dialogue: Path) -> list[tuple[float, float, str]]:
        return []


class FromTranscript(Diarizer):
    """The transcriber already labelled speakers (ElevenLabs Scribe)."""

    name = "transcript"
    tier = "standard"
    description = "speaker labels from the transcriber"

    def diarize(self, dialogue: Path) -> list[tuple[float, float, str]]:
        return []
