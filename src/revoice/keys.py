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
    "ELEVENLABS_API_KEY": "ElevenLabs (Premium voices)",
    "AUDIOSHAKE_API_KEY": "AudioShake (Premium sound separation)",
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
    return {k: v for k, v in data.items() if k in KEYS and isinstance(v, str) and v}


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
    if name not in KEYS:
        raise ValueError(f"unknown key {name}")
    value = value.strip()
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
