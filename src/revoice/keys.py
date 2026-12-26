"""Service keys typed into the app's Settings, kept in `~/.revoice/keys.json` (readable by the owner
only) so people don't need to set environment variables. A real environment variable wins."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .atomic import replace

KEYS = {
    "ANTHROPIC_API_KEY": "Claude (translation)",
    "HF_TOKEN": "Hugging Face (telling voices apart)",
    "ELEVENLABS_API_KEY": "ElevenLabs (voices and listening)",
    "AUDIOSHAKE_API_KEY": "AudioShake (sound separation)",
}
# Which model does the work, for who wants another one than the usual.
SETTINGS = {
    "REVOICE_CLAUDE_MODEL": "Claude model that translates",
    "REVOICE_CLAUDE_EFFORT": "How hard Claude thinks: low, medium, high, xhigh or max",
    "REVOICE_OLLAMA_MODEL": "Ollama model that translates",
    "OLLAMA_HOST": "Address where Ollama runs",
    "REVOICE_WHISPER_MODEL": "Whisper model that listens",
    "REVOICE_SCRIBE_MODEL": "Scribe model that listens",
    "REVOICE_PYANNOTE_MODEL": "pyannote model that tells voices apart",
    "REVOICE_ELEVENLABS_MODEL": "ElevenLabs model for clones",
}
_from_file: set[str] = set()        # names this process took from the file, not the environment


def home() -> Path:
    return Path(os.environ.get("REVOICE_HOME", Path.home() / ".revoice"))


def _path() -> Path:
    return home() / "keys.json"


def _read() -> dict[str, str]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in data.items() if (k in KEYS or k in SETTINGS) and isinstance(v, str) and v}


def load_into_env() -> None:
    for name, value in _read().items():
        if not os.environ.get(name):
            os.environ[name] = value
            _from_file.add(name)


def write_private(path: Path, text: str) -> None:
    """Write a file only its owner can read, replacing it in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    replace(tmp, path)


def save(name: str, value: str) -> None:
    """Store a key, or remove it when `value` is empty. Takes effect at once."""
    if name not in KEYS and name not in SETTINGS:
        raise ValueError(f"unknown key {name}")
    value = value.strip()
    if name == "REVOICE_CLAUDE_EFFORT" and value not in ("", "low", "medium", "high", "xhigh", "max"):
        raise ValueError("Choose low, medium, high, xhigh or max.")
    data = _read()
    if value:
        data[name] = value
        os.environ[name] = value
        _from_file.add(name)
    else:
        data.pop(name, None)
        if name in _from_file:
            os.environ.pop(name, None)
            _from_file.discard(name)
    write_private(_path(), json.dumps(data, indent=1))


def status() -> list[dict]:
    """Which keys are set, and where. Never returns the keys themselves."""
    return [{"name": n, "label": label, "set": bool(os.environ.get(n)),
             "source": "app" if n in _from_file else "environment" if os.environ.get(n) else None}
            for n, label in KEYS.items()]


def settings() -> list[dict]:
    """The other settings with their values; empty means the usual one."""
    return [{"name": n, "label": label, "value": os.environ.get(n, ""),
             "source": "app" if n in _from_file else "environment" if os.environ.get(n) else None}
            for n, label in SETTINGS.items()]
