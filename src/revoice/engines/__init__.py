"""Engine registry and automatic choice per stage, quality tier and language."""

from __future__ import annotations

from .base import (Context, Diarizer, Engine, EngineUnavailable, LineRequest, OutOfCredits, Refused,
                   Segment, Separator, Stems, Transcriber, Transcript, Translator, VoiceEngine)
from .separation import AudioShakeSeparator, DemucsSeparator, MixedSeparator, NoSeparation
from .transcription import (ElevenLabsScribe, FasterWhisper, FromTranscript, PyannoteDiarizer,
                            SingleSpeaker, SubtitleTranscriber, TakeListener)
from .translation import ClaudeTranslator, OllamaTranslator, SubtitleHintTranslator
from .voice import (ChatterboxVoice, DialogueVoice, ElevenLabsVoice, PlaceholderVoice,
                    VoxCPMVoice)

STAGES: dict[str, list[type[Engine]]] = {
    "separator": [DemucsSeparator, MixedSeparator, AudioShakeSeparator, NoSeparation],
    "transcriber": [FasterWhisper, ElevenLabsScribe, SubtitleTranscriber],
    "diarizer": [PyannoteDiarizer, FromTranscript, SingleSpeaker],
    "translator": [ClaudeTranslator, OllamaTranslator, SubtitleHintTranslator],
    "voice": [DialogueVoice, VoxCPMVoice, ChatterboxVoice, ElevenLabsVoice, PlaceholderVoice],
}

# Preference order per quality tier. Fallback-tier engines are tried last and come with a warning;
# the placeholder voice is never picked automatically.
PREFERENCE: dict[str, dict[str, list[str]]] = {
    "standard": {
        "separator": ["demucs", "audioshake", "none"],
        "transcriber": ["faster-whisper", "scribe", "subtitles"],
        "diarizer": ["pyannote", "single"],
        "translator": ["claude", "ollama", "hints"],
        "voice": ["voxcpm", "chatterbox", "elevenlabs"],
    },
    "premium": {
        "separator": ["audioshake", "demucs", "none"],
        "transcriber": ["scribe", "faster-whisper", "subtitles"],
        "diarizer": ["pyannote", "single"],
        "translator": ["claude", "ollama", "hints"],
        "voice": ["dialogue", "elevenlabs", "voxcpm", "chatterbox"],
    },
}


def get(stage: str, name: str) -> type[Engine]:
    for cls in STAGES[stage]:
        if cls.name == name:
            return cls
    names = ", ".join(c.name for c in STAGES[stage])
    raise ValueError(f"unknown {stage} engine {name!r}; choose from {names}")


def choose(stage: str, requested: str, quality: str, lang: str | None = None,
           ctx: Context | None = None) -> tuple[type[Engine], list[str]]:
    """Pick an engine. Returns the class and notes on what was skipped and why.

    An explicitly requested engine must work, or EngineUnavailable says how to fix it.
    """
    if requested != "auto":
        cls = get(stage, requested)
        reason = cls.check(ctx)
        if reason:
            raise EngineUnavailable(f"{stage} engine '{cls.name}' can't run: {reason}")
        if not cls.supports(lang):
            raise EngineUnavailable(f"{stage} engine '{cls.name}' does not support '{lang}'")
        return cls, []
    notes: list[str] = []
    for name in PREFERENCE[quality][stage]:
        cls = get(stage, name)
        if not cls.supports(lang):
            notes.append(f"{name}: no '{lang}'")
            continue
        reason = cls.check(ctx)
        if reason:
            notes.append(f"{name}: {reason}")
            continue
        return cls, notes
    raise EngineUnavailable(
        f"No {stage} engine can run here for '{lang}'. Options:\n  " + "\n  ".join(notes))


def status(lang: str | None = None) -> list[tuple[str, str, str, str | None]]:
    """(stage, engine, description, problem) for every engine, for `revoice doctor`."""
    rows = []
    for stage, classes in STAGES.items():
        for cls in classes:
            problem = cls.check(None)
            if problem is None and lang and not cls.supports(lang):
                problem = f"does not support '{lang}'"
            rows.append((stage, cls.name, cls.description, problem))
    return rows


__all__ = ["Context", "Diarizer", "Engine", "EngineUnavailable", "LineRequest", "OutOfCredits",
           "Refused", "Segment", "Separator", "Stems", "Transcriber", "Transcript", "Translator", "VoiceEngine",
           "TakeListener", "STAGES", "PREFERENCE", "choose", "get", "status"]
